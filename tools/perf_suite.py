#!/usr/bin/env python3
"""Reproducible, dependable performance testing for artpop-rust (local & CI).

Zero third-party dependencies (Python 3.10+ stdlib only) and completely offline:
uses the bundled `fixtures/lsst_feh_m1.00_10gyr_iso.csv` isochrone.

Why this harness is dependable on both laptops and shared GitHub Actions runners:
  1. Interleaved ABBA paired A/B (`ab` subcommand): runs `base` and `head`
     binaries back-to-back on the exact same machine in alternating order
     (`base, head`, `head, base`, ...), cancelling host/thermal/neighbor drift.
  2. Multi-metric capture per sample: wall time, internal in-process `elapsed_ms`
     (free of OS process spawn noise), exact child `ru_maxrss` via `os.wait4`,
     artifact-store disk bytes, exported file bytes, and 1-minute load average.
  3. Untimed scientific verification on every sample (and cross-binary output
     consistency in `ab` mode) so broken outputs can never pass as "faster".
  4. Deterministic bootstrap 95% confidence intervals on paired ratios plus CV%
     noise diagnostics; regressions trigger only when BOTH the median exceeds
     the threshold AND the 95% CI excludes 1.0 (avoiding flaky CI alerts).

Subcommands:
  run      Benchmark one binary (and optional `kernel_bench` binary) -> JSON + Markdown
  ab       Interleaved A/B benchmark of `--base-bin` vs `--head-bin` -> JSON + Markdown
  report   Render Markdown from an existing `run` or `ab` JSON report
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import select
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "fixtures" / "lsst_feh_m1.00_10gyr_iso.csv"
STICKY_MARKER = "<!-- artpop-rust-perf-report -->"

ALL_CASES = (
    "population_1m",
    "sersic_ideal_1m",
    "artificial_2k",
    "uniform_hist_10m",
    "simulate_run_2m_3band",
    "pop_10m_6band",
    "batch_artificial_2k",
)

SUITES: dict[str, tuple[str, ...]] = {
    "quick": ("population_1m", "sersic_ideal_1m", "uniform_hist_10m", "simulate_run_2m_3band"),
    "standard": (
        "population_1m",
        "sersic_ideal_1m",
        "artificial_2k",
        "uniform_hist_10m",
        "simulate_run_2m_3band",
        "pop_10m_6band",
    ),
    "full": ALL_CASES,
}

CASE_LABELS = {
    "population_1m": "1M SSP → photometry + inspect (4 CLI calls)",
    "sersic_ideal_1m": "1M SSP → Sérsic 801² → Moffat 41² ideal → FITS (6 CLI calls)",
    "artificial_2k": "1M SSP → Plummer 2047² → detector noise → 3 FITS (8 CLI calls)",
    "uniform_hist_10m": "10M uniform positions → 2047² histogram → FITS (3 CLI calls)",
    "simulate_run_2m_3band": "2M SSP → 3-band 1025² simulate.run → 15 FITS + 3 PNG",
    "pop_10m_6band": "10M 6-band SSP (+EEP/L/Teff) → photometry (3 CLI calls)",
    "batch_artificial_2k": "1M Plummer 2047² + 3 FITS via streaming batch session",
}


# ------------------------------------------------------------------ host info

def cpu_model() -> str:
    if sys.platform == "linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def loadavg_1m() -> float | None:
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return None


def rusage_rss_bytes(ru_maxrss: int) -> int:
    # macOS reports ru_maxrss in bytes; Linux/BSD report KiB.
    return int(ru_maxrss) if sys.platform == "darwin" else int(ru_maxrss) * 1024


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def binary_info(binary: Path, label: str, ref: str | None = None) -> dict[str, Any]:
    binary = binary.resolve()
    version = subprocess.check_output([str(binary), "--version"], text=True).strip()
    return {
        "label": label,
        "ref": ref,
        "path": str(binary),
        "version": version,
        "size_bytes": binary.stat().st_size,
        "sha256": file_sha256(binary),
    }


def make_env(threads: int | None) -> dict[str, str]:
    env = os.environ.copy()
    if threads is not None:
        env["RAYON_NUM_THREADS"] = str(threads)
    return env


# ------------------------------------------------------------ process runners

class CliRunner:
    """Drives `artpop-rust invoke` subprocesses and collects timing + exact RSS."""

    def __init__(self, binary: Path, art_dir: Path, env: dict[str, str], extra_args: tuple[str, ...] = ()):
        self.binary = str(binary.resolve())
        self.art_dir = art_dir
        self.env = env
        self.extra_args = extra_args
        self.wall_ms = 0.0
        self.inproc_ms = 0.0
        self.peak_rss_bytes = 0
        self.steps: list[dict[str, Any]] = []

    def invoke(self, op: str, **req: Any) -> dict[str, Any]:
        payload = json.dumps({"schema_version": "1", **req}).encode()
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [self.binary, "--artifact-dir", str(self.art_dir), *self.extra_args, "invoke", op, "--input", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=self.env,
        )
        assert proc.stdin and proc.stdout and proc.stderr
        proc.stdin.write(payload)
        proc.stdin.close()
        stdout = proc.stdout.read().decode()
        stderr = proc.stderr.read().decode()
        _, status, rusage = os.wait4(proc.pid, 0)
        wall = (time.perf_counter() - t0) * 1000.0
        rc = os.waitstatus_to_exitcode(status)
        if rc != 0:
            raise RuntimeError(f"{op} failed (rc={rc}): {stdout[:800]} {stderr[:800]}")
        env_out = json.loads(stdout)
        if env_out.get("status") != "completed":
            raise RuntimeError(f"{op} did not complete: {env_out}")
        inproc = float(env_out.get("metrics", {}).get("elapsed_ms", 0.0))
        rss = rusage_rss_bytes(rusage.ru_maxrss)
        self.wall_ms += wall
        self.inproc_ms += inproc
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        self.steps.append({"op": op, "wall_ms": round(wall, 3), "inproc_ms": round(inproc, 3), "rss_bytes": rss})
        return env_out


def supports_streaming_batch(binary: Path, env: dict[str, str], timeout_s: float = 3.0) -> bool:
    """Return True if `binary batch --input -` responds per line before stdin EOF."""
    with tempfile.TemporaryDirectory(prefix="artpop-batch-probe-") as td:
        proc = subprocess.Popen(
            [str(binary.resolve()), "--artifact-dir", td, "batch", "--input", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert proc.stdin and proc.stdout
        try:
            probe = b'{"operation":"system.capabilities","request":{"schema_version":"1"}}\n'
            proc.stdin.write(probe)
            proc.stdin.flush()
            ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
            if not ready:
                return False
            line = proc.stdout.readline()
            if not line:
                return False
            return json.loads(line.decode()).get("status") == "completed"
        except Exception:
            return False
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
            proc.wait()


def run_batch_case(
    binary: Path,
    work_dir: Path,
    env: dict[str, str],
    steps_fn: Callable[[Callable[..., dict[str, Any]]], dict[str, Any]],
    step_timeout_s: float = 120.0,
) -> dict[str, Any]:
    art_dir = work_dir / "art"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [str(binary.resolve()), "--artifact-dir", str(art_dir), "batch", "--input", "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=env,
    )
    assert proc.stdin and proc.stdout and proc.stderr
    inproc = 0.0
    step_list: list[dict[str, Any]] = []

    def send(op: str, **req: Any) -> dict[str, Any]:
        nonlocal inproc
        line_in = (json.dumps({"operation": op, "request": {"schema_version": "1", **req}}) + "\n").encode()
        st0 = time.perf_counter()
        proc.stdin.write(line_in)
        proc.stdin.flush()
        ready, _, _ = select.select([proc.stdout], [], [], step_timeout_s)
        if not ready:
            proc.kill()
            proc.wait()
            raise TimeoutError(f"batch timed out after {step_timeout_s}s waiting for {op} (binary may not support streaming batch)")
        raw = proc.stdout.readline()
        if not raw:
            err = proc.stderr.read().decode(errors="replace")
            raise RuntimeError(f"batch EOF on {op}: {err}")
        env_out = json.loads(raw.decode())
        if env_out.get("status") != "completed":
            raise RuntimeError(f"batch {op} failed: {env_out}")
        el = float(env_out.get("metrics", {}).get("elapsed_ms", 0.0))
        inproc += el
        step_list.append({"op": op, "wall_ms": round((time.perf_counter() - st0) * 1000.0, 3), "inproc_ms": round(el, 3)})
        return env_out

    checks = steps_fn(send)
    proc.stdin.close()
    _, status, rusage = os.wait4(proc.pid, 0)
    wall = (time.perf_counter() - t0) * 1000.0
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError(f"batch failed (rc={rc}): {proc.stderr.read().decode(errors='replace')}")
    return {
        "wall_ms": wall,
        "inproc_ms": inproc,
        "peak_rss_bytes": rusage_rss_bytes(rusage.ru_maxrss),
        "artifact_bytes": dir_bytes(art_dir),
        "output_bytes": dir_bytes(out_dir),
        "checks": checks,
        "steps": step_list,
    }


# ----------------------------------------------------------- workflow catalog

def execute_case(case: str, binary: Path, work_root: Path | None, env: dict[str, str]) -> dict[str, Any]:
    """Run one workflow sample in an immediately-cleaned isolated temp dir."""
    if work_root is not None:
        work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"artpop-perf-{case}-", dir=str(work_root) if work_root else None) as td:
        return _execute_case_in_dir(case, binary, Path(td), env)


def _execute_case_in_dir(case: str, binary: Path, work_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    """Execute one workflow sample inside `work_dir`, validate outputs, and return metrics."""
    load_before = loadavg_1m()
    art_dir = work_dir / "art"
    out_dir = work_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixture = str(FIXTURE)

    if case == "batch_artificial_2k":
        def batch_steps(send: Callable[..., dict[str, Any]]) -> dict[str, Any]:
            iso = {"artifact_id": send("isochrone.import", format="csv", path=fixture, magnitude_columns={"LSST_g": "LSST_g", "LSST_i": "LSST_i"}, magnitude_system="AB")["result"]["isochrone_artifact_id"]}
            pop = {"artifact_id": send("population.build", isochrone=iso, normalization={"kind": "count", "value": 1_000_000}, distance={"value": 5, "unit": "Mpc"}, execution={"seed": "0000000000000004"})["result"]["population_artifact_id"]}
            src = {"artifact_id": send("source.build", population=pop, spatial_model={"kind": "plummer", "scale_radius": {"value": 50, "unit": "pc"}}, geometry={"width": 2047, "height": 2047, "pixel_scale_arcsec": 0.2}, execution={"seed": "0000000000000005"})["result"]["source_artifact_id"]}
            psf = {"artifact_id": send("psf.build", kind="moffat", fwhm={"value": 0.7, "unit": "arcsec"}, pixel_scale_arcsec=0.2, width=41, height=41)["result"]["psf_artifact_id"]}
            obs = send("observe.artificial", source=src, instrument={"kind": "physical", "photometric_systems": ["LSST"], "diameter": {"value": 6.4, "unit": "m"}, "read_noise_electrons": 4}, bandpass="LSST_i", exposure_s=900, sky_sb_mag_arcsec2=21, psf=psf, output_zpt=27, execution={"seed": "0000000000000006"})["result"]
            oid = obs["observation_artifact_id"]
            for plane in ("image", "source_counts", "raw_counts"):
                dest = out_dir / f"{plane}.fits"
                send("artifact.export", artifact_id=oid, destination=str(dest), format="fits", plane=plane)
                assert dest.is_file() and dest.stat().st_size > 2047 * 2047 * 8
            return {"expected_source_counts": obs["expected_source_counts"], "sky_counts": obs["sky_counts"]}

        res = run_batch_case(binary, work_dir, env, batch_steps)
        res["load_before"] = load_before
        res["load_after"] = loadavg_1m()
        return res

    cli = CliRunner(binary, art_dir, env)
    checks: dict[str, Any] = {}

    if case == "population_1m":
        iso = {"artifact_id": cli.invoke("isochrone.import", format="csv", path=fixture, magnitude_columns={"LSST_g": "LSST_g", "LSST_i": "LSST_i"}, magnitude_system="AB")["result"]["isochrone_artifact_id"]}
        pop = {"artifact_id": cli.invoke("population.build", isochrone=iso, normalization={"kind": "count", "value": 1_000_000}, distance={"value": 10, "unit": "pc"}, execution={"seed": "0000000000000001"})["result"]["population_artifact_id"]}
        phot = cli.invoke("population.photometry", **pop, bands=["LSST_g", "LSST_i"], metrics=["total_mag", "sbf_mag"])["result"]
        info = cli.invoke("population.inspect", **pop, fields=["num_stars_discrete", "total_mass_msun"])["result"]
        assert info["num_stars_discrete"] == 1_000_000
        assert math.isfinite(phot["total_mag"]["LSST_i"]) and math.isfinite(phot["sbf_mag"]["LSST_i"])
        checks = {
            "num_stars": info["num_stars_discrete"],
            "total_mass_msun": info["total_mass_msun"],
            "total_mag_g": phot["total_mag"]["LSST_g"],
            "total_mag_i": phot["total_mag"]["LSST_i"],
            "sbf_mag_i": phot["sbf_mag"]["LSST_i"],
        }

    elif case == "sersic_ideal_1m":
        iso = {"artifact_id": cli.invoke("isochrone.import", format="csv", path=fixture, magnitude_columns={"LSST_g": "LSST_g", "LSST_i": "LSST_i"}, magnitude_system="AB")["result"]["isochrone_artifact_id"]}
        pop = {"artifact_id": cli.invoke("population.build", isochrone=iso, normalization={"kind": "count", "value": 1_000_000}, distance={"value": 5, "unit": "Mpc"}, execution={"seed": "0000000000000002"})["result"]["population_artifact_id"]}
        src = {"artifact_id": cli.invoke("source.build", population=pop, spatial_model={"kind": "sersic", "effective_radius": {"value": 218, "unit": "pc"}, "n": 1.0, "ellipticity": 0.3, "theta": {"value": 30, "unit": "deg"}}, geometry={"width": 801, "height": 801, "pixel_scale_arcsec": 0.2}, execution={"seed": "0000000000000003"})["result"]["source_artifact_id"]}
        psf = {"artifact_id": cli.invoke("psf.build", kind="moffat", fwhm={"value": 0.7, "unit": "arcsec"}, pixel_scale_arcsec=0.2, width=41, height=41)["result"]["psf_artifact_id"]}
        obs = cli.invoke("observe.ideal", source=src, bandpass="LSST_i", psf=psf, output_zpt=27)["result"]
        dest = out_dir / "image.fits"
        cli.invoke("artifact.export", artifact_id=obs["observation_artifact_id"], destination=str(dest), format="fits")
        assert dest.is_file() and dest.stat().st_size > 801 * 801 * 8
        assert obs["image_sum"] > 0 and obs["histogram"]["deposited"] > 900_000
        checks = {"image_sum": obs["image_sum"], "deposited": obs["histogram"]["deposited"]}

    elif case == "artificial_2k":
        iso = {"artifact_id": cli.invoke("isochrone.import", format="csv", path=fixture, magnitude_columns={"LSST_g": "LSST_g", "LSST_i": "LSST_i"}, magnitude_system="AB")["result"]["isochrone_artifact_id"]}
        pop = {"artifact_id": cli.invoke("population.build", isochrone=iso, normalization={"kind": "count", "value": 1_000_000}, distance={"value": 5, "unit": "Mpc"}, execution={"seed": "0000000000000004"})["result"]["population_artifact_id"]}
        src = {"artifact_id": cli.invoke("source.build", population=pop, spatial_model={"kind": "plummer", "scale_radius": {"value": 50, "unit": "pc"}}, geometry={"width": 2047, "height": 2047, "pixel_scale_arcsec": 0.2}, execution={"seed": "0000000000000005"})["result"]["source_artifact_id"]}
        psf = {"artifact_id": cli.invoke("psf.build", kind="moffat", fwhm={"value": 0.7, "unit": "arcsec"}, pixel_scale_arcsec=0.2, width=41, height=41)["result"]["psf_artifact_id"]}
        obs = cli.invoke("observe.artificial", source=src, instrument={"kind": "physical", "photometric_systems": ["LSST"], "diameter": {"value": 6.4, "unit": "m"}, "read_noise_electrons": 4}, bandpass="LSST_i", exposure_s=900, sky_sb_mag_arcsec2=21, psf=psf, output_zpt=27, execution={"seed": "0000000000000006"})["result"]
        for plane in ("image", "source_counts", "raw_counts"):
            dest = out_dir / f"{plane}.fits"
            cli.invoke("artifact.export", artifact_id=obs["observation_artifact_id"], destination=str(dest), format="fits", plane=plane)
            assert dest.is_file() and dest.stat().st_size > 2047 * 2047 * 8
        assert obs["expected_source_counts"] > 0 and obs["sky_counts"] > 0
        checks = {"expected_source_counts": obs["expected_source_counts"], "sky_counts": obs["sky_counts"]}

    elif case == "uniform_hist_10m":
        geom = {"width": 2047, "height": 2047, "coordinates": "artpop-0.1.2"}
        pos = {"artifact_id": cli.invoke("spatial.sample", distribution={"kind": "uniform"}, count=10_000_000, geometry=geom, execution={"seed": "0000000000000007"})["result"]["positions_artifact_id"]}
        img = cli.invoke("image.histogram", positions=pos)["result"]
        dest = out_dir / "image.fits"
        cli.invoke("artifact.export", artifact_id=img["image_artifact_id"], destination=str(dest), format="fits")
        assert dest.is_file() and dest.stat().st_size > 2047 * 2047 * 8
        assert img["sum"] > 9_980_000
        checks = {"deposited": img["sum"]}

    elif case == "simulate_run_2m_3band":
        iso = {"artifact_id": cli.invoke("isochrone.import", format="csv", path=fixture, magnitude_columns={f"LSST_{b}": f"LSST_{b}" for b in "ugrizy"}, magnitude_system="AB")["result"]["isochrone_artifact_id"]}
        sim = cli.invoke(
            "simulate.run",
            population={"isochrone": iso, "normalization": {"kind": "count", "value": 2_000_000}, "imf": {"kind": "kroupa"}, "distance": {"value": 5, "unit": "Mpc"}},
            source={"spatial_model": {"kind": "sersic", "effective_radius": {"value": 250, "unit": "pc"}, "n": 0.8, "ellipticity": 0.3, "theta": {"value": 135, "unit": "deg"}}, "geometry": {"width": 1025, "height": 1025, "pixel_scale_arcsec": 0.2}},
            psf={"kind": "moffat", "fwhm": {"value": 0.6, "unit": "arcsec"}, "width": 41, "height": 41},
            instrument={"kind": "physical", "photometric_systems": ["LSST"], "diameter": {"value": 6.4, "unit": "m"}, "read_noise_electrons": 4},
            observations=[
                {"bandpass": "LSST_g", "exposure_s": 900, "sky_sb_mag_arcsec2": 22},
                {"bandpass": "LSST_r", "exposure_s": 900, "sky_sb_mag_arcsec2": 21},
                {"bandpass": "LSST_i", "exposure_s": 1800, "sky_sb_mag_arcsec2": 20},
            ],
            render={"kind": "artificial", "boundary": "wrap", "output_zpt": 27},
            outputs={"directory": str(out_dir), "export_formats": ["fits", "png"], "include_variance": True},
            execution={"seed": "0000000000000064"},
        )["result"]
        for band in ("LSST_g", "LSST_r", "LSST_i"):
            assert (out_dir / f"{band}_image.fits").is_file()
            assert (out_dir / f"{band}_expected_variance_calibrated.fits").is_file()
            assert (out_dir / f"{band}_preview.png").is_file()
        obs_list = sim["stages"]["observations"]
        checks = {f"{o['bandpass']}_src_counts": o["summary"]["expected_source_counts"] for o in obs_list}

    elif case == "pop_10m_6band":
        iso = {"artifact_id": cli.invoke("isochrone.import", format="csv", path=fixture, magnitude_columns={f"LSST_{b}": f"LSST_{b}" for b in "ugrizy"}, magnitude_system="AB", eep_column="EEP", log_l_column="log_L", log_teff_column="log_Teff")["result"]["isochrone_artifact_id"]}
        pop = {"artifact_id": cli.invoke("population.build", isochrone=iso, normalization={"kind": "count", "value": 10_000_000}, distance={"value": 5, "unit": "Mpc"}, execution={"seed": "0000000000000009"})["result"]["population_artifact_id"]}
        phot = cli.invoke("population.photometry", **pop, bands=["LSST_g", "LSST_i"], metrics=["total_mag", "sbf_mag"])["result"]
        assert math.isfinite(phot["total_mag"]["LSST_g"]) and math.isfinite(phot["sbf_mag"]["LSST_i"])
        checks = {
            "total_mag_g": phot["total_mag"]["LSST_g"],
            "total_mag_i": phot["total_mag"]["LSST_i"],
            "sbf_mag_g": phot["sbf_mag"]["LSST_g"],
            "sbf_mag_i": phot["sbf_mag"]["LSST_i"],
        }

    else:
        raise ValueError(f"Unknown case: {case}")

    return {
        "wall_ms": cli.wall_ms,
        "inproc_ms": cli.inproc_ms,
        "peak_rss_bytes": cli.peak_rss_bytes,
        "artifact_bytes": dir_bytes(art_dir),
        "output_bytes": dir_bytes(out_dir),
        "load_before": load_before,
        "load_after": loadavg_1m(),
        "checks": checks,
        "steps": cli.steps,
    }


def verify_scientific_parity(case: str, base_checks: dict[str, Any], head_checks: dict[str, Any]) -> dict[str, Any]:
    """Cross-check scientific outputs between `base` and `head` binaries.

    Because both binaries implement `rust-v1` with identical seeds, deterministic
    scalars must match tightly (1e-9 relative / 1e-6 mag; 2% tolerance only for
    spatial models whose internal RNG stream key depends on intermediate artifact IDs).
    """
    diffs: dict[str, float] = {}
    for k, bv in base_checks.items():
        if k not in head_checks or not isinstance(bv, (int, float)):
            continue
        hv = head_checks[k]
        if bv == 0:
            rel = abs(hv - bv)
        else:
            rel = abs(hv - bv) / abs(bv)
        diffs[k] = rel
        # Deterministic photometry/histogram scalars agree to <=1e-7 (typically ~1e-14);
        # analytical sky_counts matches to <=1e-9; spatial/rendered totals agree to <=1e-3
        # across minor floating-point order or fast-math differences.
        if case in ("population_1m", "pop_10m_6band", "uniform_hist_10m"):
            tol = 1e-7
        elif k == "sky_counts":
            tol = 1e-9
        else:
            tol = 1e-3
        if rel > tol:
            raise AssertionError(f"Scientific parity failed for {case}.{k}: base={bv} vs head={hv} (rel={rel:.3e} > {tol})")
    return {"max_rel_diff": max(diffs.values()) if diffs else 0.0, "fields": diffs}


# ------------------------------------------------------------ statistical math

def quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    walls = sorted(s["wall_ms"] for s in samples)
    inprocs = sorted(s["inproc_ms"] for s in samples)
    rss = sorted(s["peak_rss_bytes"] for s in samples)
    art = sorted(s["artifact_bytes"] for s in samples)
    out = sorted(s["output_bytes"] for s in samples)
    loads = [v for s in samples for v in (s.get("load_before"), s.get("load_after")) if v is not None]
    med_wall = statistics.median(walls)
    cv_wall = (statistics.stdev(walls) / statistics.mean(walls) * 100.0) if len(walls) >= 2 and statistics.mean(walls) > 0 else 0.0
    med_inproc = statistics.median(inprocs)
    cv_inproc = (statistics.stdev(inprocs) / statistics.mean(inprocs) * 100.0) if len(inprocs) >= 2 and statistics.mean(inprocs) > 0 else 0.0
    return {
        "n": len(samples),
        "wall_ms": {
            "median": med_wall,
            "min": walls[0],
            "max": walls[-1],
            "iqr": quantile(walls, 0.75) - quantile(walls, 0.25),
            "cv_pct": round(cv_wall, 2),
        },
        "inproc_ms": {
            "median": med_inproc,
            "min": inprocs[0],
            "max": inprocs[-1],
            "iqr": quantile(inprocs, 0.75) - quantile(inprocs, 0.25),
            "cv_pct": round(cv_inproc, 2),
        },
        "peak_rss_bytes": {
            "median": int(statistics.median(rss)),
            "min": rss[0],
            "max": rss[-1],
        },
        "artifact_bytes": int(statistics.median(art)),
        "output_bytes": int(statistics.median(out)),
        "load_range": [min(loads), max(loads)] if loads else None,
        "checks": samples[0]["checks"],
        "samples": samples,
    }


def paired_ratio_ci(base_vals: list[float], head_vals: list[float], n_boot: int = 2000, seed: int = 2026) -> dict[str, float]:
    """Paired speedup `base / head` with deterministic bootstrap 95% CI.

    Values > 1.0 mean `head` is faster (or uses less memory) than `base`.
    """
    assert len(base_vals) == len(head_vals) and len(base_vals) > 0
    ratios = [b / h if h > 0 else float("inf") for b, h in zip(base_vals, head_vals)]
    med = statistics.median(ratios)
    if len(ratios) == 1:
        return {"median": med, "ci95_low": med, "ci95_high": med}
    rng = random.Random(seed)
    n = len(ratios)
    boots = sorted(statistics.median(ratios[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return {
        "median": med,
        "ci95_low": quantile(boots, 0.025),
        "ci95_high": quantile(boots, 0.975),
    }


def classify_delta(ratio_ci: dict[str, float], max_regression_pct: float) -> str:
    """Classify a `base / head` ratio (>1 improved, <1 regressed)."""
    med = ratio_ci["median"]
    lo = ratio_ci["ci95_low"]
    hi = ratio_ci["ci95_high"]
    reg_threshold = 1.0 / (1.0 + max_regression_pct / 100.0)
    imp_threshold = 1.0 + 0.05  # >=5% clear improvement
    if med < reg_threshold and hi < 1.0:
        return "regression"
    if med > imp_threshold and lo > 1.0:
        return "faster"
    if lo < 0.92 and hi > 1.08:
        return "noisy"
    return "same"


def run_kernel_bench(kernel_bin: Path, env: dict[str, str], iters: int, warmup: int) -> dict[str, Any]:
    out = subprocess.check_output(
        [str(kernel_bin.resolve()), "--json", "--iters", str(iters), "--warmup", str(warmup)],
        text=True,
        env=env,
    )
    return json.loads(out)


def compare_kernel_reports(base_k: dict[str, Any], head_k: dict[str, Any], max_regression_pct: float) -> dict[str, Any]:
    b_map = {k["id"]: k for k in base_k["kernels"]}
    rows = []
    ratios = []
    regressions = []
    for hk in head_k["kernels"]:
        kid = hk["id"]
        if kid not in b_map:
            continue
        bk = b_map[kid]
        bs = bk["samples_ms"]
        hs = hk["samples_ms"]
        m = min(len(bs), len(hs))
        ci = paired_ratio_ci(bs[:m], hs[:m])
        status = classify_delta(ci, max_regression_pct)
        if status == "regression":
            regressions.append(kid)
        ratios.append(ci["median"])
        checksum_rel_diff = None
        if "checksum" in bk and "checksum" in hk:
            bc = float(bk["checksum"])
            hc = float(hk["checksum"])
            if not (math.isfinite(bc) and math.isfinite(hc)):
                raise AssertionError(f"Non-finite kernel checksum for {kid}: base={bc}, head={hc}")
            checksum_rel_diff = abs(hc - bc) / abs(bc) if bc != 0 else abs(hc - bc)
        rows.append({
            "id": kid,
            "label": hk["label"],
            "base_median_ms": bk["median_ms"],
            "head_median_ms": hk["median_ms"],
            "speedup": ci,
            "status": status,
            "checksum_rel_diff": checksum_rel_diff,
        })
    return {
        "rows": rows,
        "geomean_speedup": statistics.geometric_mean(ratios) if ratios else None,
        "regressions": regressions,
    }


# ----------------------------------------------------------- markdown report

def fmt_bytes(b: int) -> str:
    if b >= 1 << 30:
        return f"{b / (1 << 30):.2f} GiB"
    if b >= 1 << 20:
        return f"{b / (1 << 20):.1f} MiB"
    if b >= 1 << 10:
        return f"{b / (1 << 10):.1f} KiB"
    return f"{b} B"


def status_badge(status: str) -> str:
    return {
        "faster": "faster",
        "same": "same",
        "noisy": "noisy",
        "regression": "REGRESSION",
    }.get(status, status)


def render_markdown(report: dict[str, Any]) -> str:
    mode = report["mode"]
    lines = [STICKY_MARKER]
    host = report["host"]
    if mode == "ab":
        base_ref = report["base"].get("ref") or "base"
        head_ref = report["head"].get("ref") or "head"
        lines.append(f"## artpop-rust Performance Report (`{base_ref}` vs `{head_ref}`)")
        lines.append("")
        lines.append(
            f"- **Runner:** `{host['platform']}` · `{host['cpu']}` · {host['logical_cpus']} logical CPUs "
            f"(pinned `RAYON_NUM_THREADS={report['threads']}`)"
        )
        lines.append(
            f"- **Method:** interleaved ABBA paired runs (`warmup={report['warmup']}`, `repeat={report['repeat']}`), "
            f"isolated fresh temp directory per sample, exact `wait4` peak RSS, 95% bootstrap CI"
        )
        lines.append(
            f"- **Binaries:** base `{report['base']['sha256'][:12]}` ({fmt_bytes(report['base']['size_bytes'])}) vs "
            f"head `{report['head']['sha256'][:12]}` ({fmt_bytes(report['head']['size_bytes'])})"
        )
        lines.append("")

        gm = report["summary"]
        wf_regs = gm.get("regressions", [])
        k_regs = gm.get("kernel_regressions", [])
        noisy_cases = gm.get("noisy_cases", [])
        if wf_regs:
            verdict = f"REGRESSION ({len(wf_regs)} workflow(s): {', '.join(wf_regs)})"
        elif k_regs:
            verdict = f"KERNEL REGRESSION ({len(k_regs)} kernel(s): {', '.join(k_regs)})"
        else:
            verdict = "PASS"
        thresholds = report.get("thresholds", {})
        t_thr = thresholds.get("max_time_regression_pct", 15.0)
        r_thr = thresholds.get("max_rss_regression_pct", 15.0)
        lines.append(
            f"**Summary:** **{gm['geomean_wall_speedup']:.2f}×** geomean wall speedup "
            f"(**{gm['geomean_inproc_speedup']:.2f}×** in-process) · "
            f"**{gm['geomean_rss_reduction']:.2f}×** geomean peak RSS reduction · "
            f"Thresholds: `>{t_thr:g}%` time / `>{r_thr:g}%` RSS (95% CI excluding 1.0×) · "
            f"Verdict: **{verdict}**"
        )
        if noisy_cases:
            lines.append(
                f"> **Noise notice:** elevated variance observed in {', '.join(f'`{c}`' for c in noisy_cases)} "
                f"(shared-runner jitter; re-run if borderline)."
            )
        skipped = report.get("skipped_cases") or {}
        if skipped:
            notes = "; ".join(f"`{k}` ({v})" for k, v in skipped.items())
            lines.append(f"> **Skipped cases:** {notes}")
        lines.append("")
        lines.append("### End-to-End Workflows")
        lines.append("")
        lines.append("| Workflow | Base Wall | Head Wall | Speedup (95% CI) | In-Proc Speedup | Base RSS | Head RSS | Mem Ratio | Artifact Disk | Status |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for name, c in report["cases"].items():
            bw = c["base"]["wall_ms"]["median"]
            hw = c["head"]["wall_ms"]["median"]
            ws = c["wall_speedup"]
            ips = c["inproc_speedup"]
            br = c["base"]["peak_rss_bytes"]["median"]
            hr = c["head"]["peak_rss_bytes"]["median"]
            rr = c["rss_ratio"]["median"]
            ba = c["base"]["artifact_bytes"]
            ha = c["head"]["artifact_bytes"]
            disk_str = f"{fmt_bytes(ba)} → {fmt_bytes(ha)}"
            st = status_badge(c["status"])
            lines.append(
                f"| `{name}` | {bw:.1f} ms | {hw:.1f} ms | "
                f"**{ws['median']:.2f}×** ({ws['ci95_low']:.2f}–{ws['ci95_high']:.2f}×) | "
                f"{ips['median']:.2f}× | {br / (1 << 20):.1f} MiB | {hr / (1 << 20):.1f} MiB | "
                f"**{rr:.2f}×** | {disk_str} | {st} |"
            )

        lines.append("")
        lines.append("<details>")
        lines.append("<summary>Sample spread, load averages, and scientific parity checks</summary>")
        lines.append("")
        lines.append("| Workflow | Base CV% | Head CV% | Load Range | Max Scientific Rel Diff |")
        lines.append("| --- | ---: | ---: | --- | ---: |")
        for name, c in report["cases"].items():
            bcv = c["base"]["wall_ms"]["cv_pct"]
            hcv = c["head"]["wall_ms"]["cv_pct"]
            loads = [x for lr in (c["base"]["load_range"], c["head"]["load_range"]) if lr for x in lr]
            lstr = f"{min(loads):.2f}–{max(loads):.2f}" if loads else "n/a"
            mdiff = c.get("parity", {}).get("max_rel_diff", 0.0)
            lines.append(f"| `{name}` | {bcv:.1f}% | {hcv:.1f}% | {lstr} | {mdiff:.2e} |")
        lines.append("")
        lines.append("</details>")

        if report.get("kernels_ab"):
            kab = report["kernels_ab"]
            lines.append("")
            lines.append(f"### Core Kernels (geomean **{kab['geomean_speedup']:.2f}×**)")
            lines.append("")
            lines.append("| Kernel | Base | Head | Speedup (95% CI) | Status |")
            lines.append("| --- | ---: | ---: | ---: | --- |")
            for row in kab["rows"]:
                sp = row["speedup"]
                lines.append(
                    f"| `{row['id']}` | {row['base_median_ms']:.2f} ms | {row['head_median_ms']:.2f} ms | "
                    f"**{sp['median']:.2f}×** ({sp['ci95_low']:.2f}–{sp['ci95_high']:.2f}×) | {status_badge(row['status'])} |"
                )
        elif report.get("head_kernels"):
            hk = report["head_kernels"]
            lines.append("")
            lines.append("### Core Kernels (Head baseline — base predates `kernel_bench`)")
            lines.append("")
            lines.append("| Kernel | Median | Min | IQR | ns / item |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for k in hk["kernels"]:
                lines.append(f"| `{k['id']}` | {k['median_ms']:.2f} ms | {k['min_ms']:.2f} ms | {k['iqr_ms']:.2f} ms | {k['ns_per_item']:.2f} |")
    else:
        ref = report["binary"].get("ref") or report["binary"]["version"]
        lines.append(f"## artpop-rust Performance Baseline (`{ref}`)")
        lines.append("")
        lines.append(
            f"- **Runner:** `{host['platform']}` · `{host['cpu']}` · {host['logical_cpus']} logical CPUs "
            f"(pinned `RAYON_NUM_THREADS={report['threads']}`)"
        )
        lines.append(
            f"- **Binary:** `{report['binary']['sha256'][:12]}` ({fmt_bytes(report['binary']['size_bytes'])}) · "
            f"`warmup={report['warmup']}`, `repeat={report['repeat']}`"
        )
        lines.append("")
        lines.append("### End-to-End Workflows")
        lines.append("")
        lines.append("| Workflow | Wall Median (min–max) | CV% | In-Proc Median | Peak RSS | Artifact Disk |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for name, c in report["cases"].items():
            w = c["wall_ms"]
            ip = c["inproc_ms"]
            rss = c["peak_rss_bytes"]["median"] / (1 << 20)
            lines.append(
                f"| `{name}` | **{w['median']:.1f} ms** ({w['min']:.1f}–{w['max']:.1f}) | {w['cv_pct']:.1f}% | "
                f"{ip['median']:.1f} ms | {rss:.1f} MiB | {fmt_bytes(c['artifact_bytes'])} |"
            )
        if report.get("kernels"):
            lines.append("")
            lines.append("### Core Kernels")
            lines.append("")
            lines.append("| Kernel | Median | Min | IQR | ns / item |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for k in report["kernels"]["kernels"]:
                lines.append(f"| `{k['id']}` | {k['median_ms']:.2f} ms | {k['min_ms']:.2f} ms | {k['iqr_ms']:.2f} ms | {k['ns_per_item']:.2f} |")

    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------- CLI commands

def host_metadata() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version.split()[0],
    }


def resolve_cases(suite: str, explicit: list[str] | None) -> list[str]:
    return list(explicit) if explicit else list(SUITES[suite])


def cmd_run(args: argparse.Namespace) -> int:
    cases = resolve_cases(args.suite, args.cases)
    threads = args.threads or os.cpu_count() or 1
    env = make_env(threads)
    report: dict[str, Any] = {
        "schema_version": "1",
        "mode": "single",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": host_metadata(),
        "threads": threads,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "binary": binary_info(args.bin, "head", args.ref),
        "cases": {},
    }
    work_root = args.work_dir
    for case in cases:
        for _ in range(args.warmup):
            execute_case(case, args.bin, work_root, env)
        samples = [execute_case(case, args.bin, work_root, env) for _ in range(args.repeat)]
        summary = summarize_samples(samples)
        report["cases"][case] = summary
        print(
            f"{case:24s} wall={summary['wall_ms']['median']:7.1f} ms (cv {summary['wall_ms']['cv_pct']:4.1f}%)  "
            f"inproc={summary['inproc_ms']['median']:7.1f} ms  rss={summary['peak_rss_bytes']['median'] / (1 << 20):5.1f} MiB",
            flush=True,
        )
    if args.kernel_bin and args.kernel_bin.is_file():
        report["kernels"] = run_kernel_bench(args.kernel_bin, env, iters=max(args.repeat, 5), warmup=max(args.warmup, 1))
    md = render_markdown(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md)
    else:
        print("\n" + md)
    return 0


def cmd_ab(args: argparse.Namespace) -> int:
    cases = resolve_cases(args.suite, args.cases)
    threads = args.threads or os.cpu_count() or 1
    env = make_env(threads)
    report: dict[str, Any] = {
        "schema_version": "1",
        "mode": "ab",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": host_metadata(),
        "threads": threads,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "thresholds": {
            "max_time_regression_pct": args.max_time_regression_pct,
            "max_rss_regression_pct": args.max_rss_regression_pct,
        },
        "base": binary_info(args.base_bin, "base", args.base_ref),
        "head": binary_info(args.head_bin, "head", args.head_ref),
        "cases": {},
        "skipped_cases": {},
    }
    wall_speedups: list[float] = []
    inproc_speedups: list[float] = []
    rss_ratios: list[float] = []
    regressions: list[str] = []
    noisy_cases: list[str] = []
    work_root = args.work_dir

    for case in cases:
        if case == "batch_artificial_2k":
            if not supports_streaming_batch(args.base_bin, env):
                reason = "base binary does not support streaming batch"
                report["skipped_cases"][case] = reason
                print(f"{case:24s} SKIPPED ({reason})", flush=True)
                continue
            if not supports_streaming_batch(args.head_bin, env):
                reason = "head binary does not support streaming batch"
                report["skipped_cases"][case] = reason
                print(f"{case:24s} SKIPPED ({reason})", flush=True)
                continue

        # Warmup both binaries before measured interleaved repetitions.
        for _ in range(args.warmup):
            execute_case(case, args.base_bin, work_root, env)
            execute_case(case, args.head_bin, work_root, env)

        base_samples: list[dict[str, Any]] = []
        head_samples: list[dict[str, Any]] = []
        for i in range(args.repeat):
            # ABBA alternating order cancels drift & thermal skew.
            order = ("base", "head") if i % 2 == 0 else ("head", "base")
            for which in order:
                b = args.base_bin if which == "base" else args.head_bin
                res = execute_case(case, b, work_root, env)
                if which == "base":
                    base_samples.append(res)
                else:
                    head_samples.append(res)

        parity = verify_scientific_parity(case, base_samples[0]["checks"], head_samples[0]["checks"])
        b_sum = summarize_samples(base_samples)
        h_sum = summarize_samples(head_samples)
        wall_ci = paired_ratio_ci([s["wall_ms"] for s in base_samples], [s["wall_ms"] for s in head_samples])
        inproc_ci = paired_ratio_ci([s["inproc_ms"] for s in base_samples], [s["inproc_ms"] for s in head_samples])
        rss_ci = paired_ratio_ci([float(s["peak_rss_bytes"]) for s in base_samples], [float(s["peak_rss_bytes"]) for s in head_samples])

        time_status = classify_delta(inproc_ci, args.max_time_regression_pct)
        rss_status = classify_delta(rss_ci, args.max_rss_regression_pct)
        status = "regression" if (time_status == "regression" or rss_status == "regression") else time_status
        if status == "regression":
            regressions.append(case)
        if status == "noisy" or b_sum["wall_ms"]["cv_pct"] > 10.0 or h_sum["wall_ms"]["cv_pct"] > 10.0:
            noisy_cases.append(case)

        wall_speedups.append(wall_ci["median"])
        inproc_speedups.append(inproc_ci["median"])
        rss_ratios.append(rss_ci["median"])

        report["cases"][case] = {
            "label": CASE_LABELS.get(case, case),
            "base": b_sum,
            "head": h_sum,
            "wall_speedup": wall_ci,
            "inproc_speedup": inproc_ci,
            "rss_ratio": rss_ci,
            "time_status": time_status,
            "rss_status": rss_status,
            "status": status,
            "parity": parity,
        }
        print(
            f"{case:24s} base={b_sum['wall_ms']['median']:7.1f}ms -> head={h_sum['wall_ms']['median']:7.1f}ms "
            f"({wall_ci['median']:5.2f}x wall, {inproc_ci['median']:5.2f}x inproc)  "
            f"rss {b_sum['peak_rss_bytes']['median'] / (1 << 20):5.1f} -> {h_sum['peak_rss_bytes']['median'] / (1 << 20):5.1f} MiB "
            f"({rss_ci['median']:5.2f}x)  [{status}]",
            flush=True,
        )

    kernel_regressions: list[str] = []
    if args.base_kernel_bin and args.base_kernel_bin.is_file() and args.head_kernel_bin and args.head_kernel_bin.is_file():
        # Run interleaved rounds of kernel_bench so kernel A/B also cancels host drift.
        rounds = max(args.repeat, 3)
        b_samples: dict[str, list[float]] = {}
        h_samples: dict[str, list[float]] = {}
        b_ck: dict[str, float] = {}
        h_ck: dict[str, float] = {}
        labels: dict[str, str] = {}
        for i in range(rounds):
            order = ("base", "head") if i % 2 == 0 else ("head", "base")
            for which in order:
                kbin = args.base_kernel_bin if which == "base" else args.head_kernel_bin
                kres = run_kernel_bench(kbin, env, iters=3, warmup=1)
                target = b_samples if which == "base" else h_samples
                ck_map = b_ck if which == "base" else h_ck
                for k in kres["kernels"]:
                    labels[k["id"]] = k["label"]
                    target.setdefault(k["id"], []).append(k["median_ms"])
                    if "checksum" in k and k["id"] not in ck_map:
                        ck_map[k["id"]] = k["checksum"]
        bk_agg = {"kernels": [{"id": kid, "label": labels[kid], "median_ms": statistics.median(vals), "samples_ms": vals, **({"checksum": b_ck[kid]} if kid in b_ck else {})} for kid, vals in b_samples.items()]}
        hk_agg = {"kernels": [{"id": kid, "label": labels[kid], "median_ms": statistics.median(vals), "samples_ms": vals, **({"checksum": h_ck[kid]} if kid in h_ck else {})} for kid, vals in h_samples.items()]}
        report["kernels_ab"] = compare_kernel_reports(bk_agg, hk_agg, args.max_time_regression_pct)
        kernel_regressions = report["kernels_ab"]["regressions"]
    elif args.head_kernel_bin and args.head_kernel_bin.is_file():
        report["head_kernels"] = run_kernel_bench(args.head_kernel_bin, env, iters=max(args.repeat, 5), warmup=max(args.warmup, 1))

    report["summary"] = {
        "geomean_wall_speedup": statistics.geometric_mean(wall_speedups) if wall_speedups else 1.0,
        "geomean_inproc_speedup": statistics.geometric_mean(inproc_speedups) if inproc_speedups else 1.0,
        "geomean_rss_reduction": statistics.geometric_mean(rss_ratios) if rss_ratios else 1.0,
        "regressions": regressions,
        "kernel_regressions": kernel_regressions,
        "noisy_cases": noisy_cases,
    }
    md = render_markdown(report)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md)
    else:
        print("\n" + md)

    if args.fail_on_regression and regressions:
        print(f"Performance regression detected in: {', '.join(regressions)}", file=sys.stderr)
        return 1
    return 0


def _cargo_target_dir(repo_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    env_dir = os.environ.get("CARGO_TARGET_DIR")
    if env_dir:
        return Path(env_dir).resolve()
    return (repo_dir / "target").resolve()


def _cargo_build_release(src_dir: Path, target_dir: Path, offline: bool) -> tuple[Path, Path | None]:
    base_cmd = ["cargo", "build", "--release", "--target-dir", str(target_dir)]
    if offline:
        base_cmd.append("--offline")
    subprocess.run([*base_cmd, "--bin", "artpop-rust"], cwd=src_dir, check=True)
    artpop_bin = target_dir / "release" / "artpop-rust"
    kbench_src = src_dir / "crates" / "artpop-core" / "examples" / "kernel_bench.rs"
    kbench_bin: Path | None = None
    if kbench_src.is_file():
        subprocess.run([*base_cmd, "--example", "kernel_bench"], cwd=src_dir, check=True)
        cand = target_dir / "release" / "examples" / "kernel_bench"
        if cand.is_file():
            kbench_bin = cand
    return artpop_bin, kbench_bin


def cmd_ab_git(args: argparse.Namespace) -> int:
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{args.base_ref}^{{commit}}"],
        cwd=REPO_ROOT,
        text=True,
    ).strip()
    head_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
    head_label = f"{head_sha}-dirty" if dirty else head_sha
    base_label = f"{args.base_ref} ({base_sha[:7]})" if args.base_ref != base_sha[:7] else base_sha[:7]

    head_target = _cargo_target_dir(REPO_ROOT, args.head_target_dir)
    base_target = args.base_target_dir.resolve() if args.base_target_dir else (head_target / f"perf-base-{base_sha[:12]}")

    print(f"Building HEAD ({head_label}) into {head_target}...", flush=True)
    head_bin, head_kbin = _cargo_build_release(REPO_ROOT, head_target, args.offline)

    print(f"Extracting & building base {base_label} into {base_target}...", flush=True)
    with tempfile.TemporaryDirectory(prefix="artpop-perf-base-src-") as td:
        base_src = Path(td)
        archive = subprocess.check_output(["git", "archive", base_sha], cwd=REPO_ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tf:
            tf.extractall(base_src)
        base_bin, base_kbin = _cargo_build_release(base_src, base_target, args.offline)

    ab_args = argparse.Namespace(
        base_bin=base_bin,
        head_bin=head_bin,
        base_kernel_bin=base_kbin,
        head_kernel_bin=head_kbin,
        base_ref=base_label,
        head_ref=head_label,
        suite=args.suite,
        cases=args.cases,
        warmup=args.warmup,
        repeat=args.repeat,
        threads=args.threads,
        work_dir=args.work_dir,
        max_time_regression_pct=args.max_time_regression_pct,
        max_rss_regression_pct=args.max_rss_regression_pct,
        fail_on_regression=args.fail_on_regression,
        json=args.json,
        markdown=args.markdown,
    )
    return cmd_ab(ab_args)


def cmd_report(args: argparse.Namespace) -> int:
    data = json.loads(args.input.read_text())
    md = render_markdown(data)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md)
    else:
        print(md, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reproducible performance benchmark suite for artpop-rust")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Benchmark a single artpop-rust binary")
    r.add_argument("--bin", type=Path, required=True, help="Path to artpop-rust release binary")
    r.add_argument("--kernel-bin", type=Path, help="Optional path to kernel_bench release binary")
    r.add_argument("--ref", help="Git ref/SHA label recorded in the report")
    r.add_argument("--suite", choices=list(SUITES), default="standard")
    r.add_argument("--cases", nargs="+", choices=list(ALL_CASES))
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--repeat", type=int, default=5)
    r.add_argument("--threads", type=int, help="Pin RAYON_NUM_THREADS (default: all logical CPUs)")
    r.add_argument("--work-dir", type=Path, help="Optional parent directory for per-sample temporary workspaces")
    r.add_argument("--json", type=Path, help="Write raw JSON report to this path")
    r.add_argument("--markdown", type=Path, help="Write Markdown report to this path")
    r.set_defaults(func=cmd_run)

    ab = sub.add_parser("ab", help="Interleaved ABBA paired A/B benchmark of base vs head binary")
    ab.add_argument("--base-bin", type=Path, required=True, help="Path to base artpop-rust binary")
    ab.add_argument("--head-bin", type=Path, required=True, help="Path to head artpop-rust binary")
    ab.add_argument("--base-kernel-bin", type=Path, help="Optional base kernel_bench binary")
    ab.add_argument("--head-kernel-bin", type=Path, help="Optional head kernel_bench binary")
    ab.add_argument("--base-ref", default="base")
    ab.add_argument("--head-ref", default="head")
    ab.add_argument("--suite", choices=list(SUITES), default="standard")
    ab.add_argument("--cases", nargs="+", choices=list(ALL_CASES))
    ab.add_argument("--warmup", type=int, default=1)
    ab.add_argument("--repeat", type=int, default=5)
    ab.add_argument("--threads", type=int, help="Pin RAYON_NUM_THREADS (default: all logical CPUs)")
    ab.add_argument("--work-dir", type=Path, help="Optional parent directory for per-sample temporary workspaces")
    ab.add_argument("--max-time-regression-pct", type=float, default=15.0)
    ab.add_argument("--max-rss-regression-pct", type=float, default=15.0)
    ab.add_argument("--fail-on-regression", action="store_true")
    ab.add_argument("--json", type=Path, help="Write raw JSON report to this path")
    ab.add_argument("--markdown", type=Path, help="Write Markdown report to this path")
    ab.set_defaults(func=cmd_ab)

    abg = sub.add_parser("ab-git", help="Build --base-ref and current working tree, then run interleaved ABBA A/B")
    abg.add_argument("--base-ref", default="main", help="Git ref/SHA to compare against (default: main)")
    abg.add_argument("--offline", action="store_true", help="Pass --offline to cargo build")
    abg.add_argument("--base-target-dir", type=Path, help="Optional Cargo target dir for base build")
    abg.add_argument("--head-target-dir", type=Path, help="Optional Cargo target dir for head build")
    abg.add_argument("--suite", choices=list(SUITES), default="standard")
    abg.add_argument("--cases", nargs="+", choices=list(ALL_CASES))
    abg.add_argument("--warmup", type=int, default=1)
    abg.add_argument("--repeat", type=int, default=5)
    abg.add_argument("--threads", type=int, help="Pin RAYON_NUM_THREADS (default: all logical CPUs)")
    abg.add_argument("--work-dir", type=Path, help="Optional parent directory for per-sample temporary workspaces")
    abg.add_argument("--max-time-regression-pct", type=float, default=15.0)
    abg.add_argument("--max-rss-regression-pct", type=float, default=15.0)
    abg.add_argument("--fail-on-regression", action="store_true")
    abg.add_argument("--json", type=Path, help="Write raw JSON report to this path")
    abg.add_argument("--markdown", type=Path, help="Write Markdown report to this path")
    abg.set_defaults(func=cmd_ab_git)

    rep = sub.add_parser("report", help="Render Markdown from a saved JSON report")
    rep.add_argument("--input", type=Path, required=True)
    rep.add_argument("--markdown", type=Path)
    rep.set_defaults(func=cmd_report)
    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
