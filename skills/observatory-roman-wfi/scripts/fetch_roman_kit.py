#!/usr/bin/env python3
"""Download and import official NASA Roman WFI filters, zero points, and PSFs into artpop-rust.

Zero external Python dependencies (stdlib only).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

ROMAN_TECH_BASE = (
    "https://raw.githubusercontent.com/RomanSpaceTelescope/"
    "roman-technical-information/main/roman_technical_information/data/WideFieldInstrument/Imaging"
)
GSFC_PSF_ZIP = "https://asd.gsfc.nasa.gov/roman/wfi_obs_perf/PSF_20221019/psf_imaging_basic_K0V.zip"
FILTERS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]


def download(url: str, dest: str) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    name = os.path.basename(dest)
    print(f"[fetch_roman_kit] downloading {name} ...", file=sys.stderr, flush=True)
    t0 = time.monotonic()
    last_log = t0
    done = 0
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out_f:
        total = int(resp.headers.get("Content-Length") or 0)
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if total >= 5 * 1024 * 1024 and now - last_log >= 2.0:
                mib = done / (1024 * 1024)
                tot_mib = total / (1024 * 1024)
                pct = 100.0 * done / total
                rate = mib / max(now - t0, 1e-3)
                print(
                    f"[fetch_roman_kit] {name}: {mib:.1f} / {tot_mib:.1f} MiB ({pct:.0f}%, {rate:.1f} MiB/s)",
                    file=sys.stderr,
                    flush=True,
                )
                last_log = now
    os.replace(tmp, dest)
    if done >= 1024 * 1024:
        elapsed = max(time.monotonic() - t0, 1e-3)
        print(
            f"[fetch_roman_kit] downloaded {name} ({done / (1024 * 1024):.1f} MiB in {elapsed:.1f}s)",
            file=sys.stderr,
            flush=True,
        )


def resolve_artpop_cmd(bin_spec: str) -> list[str]:
    if os.path.exists(bin_spec):
        return [bin_spec]
    parts = shlex.split(bin_spec, posix=(os.name != "nt"))
    if not parts:
        parts = ["artpop-rust"]
    if parts == ["artpop-rust"] and shutil.which("artpop-rust") is None:
        if shutil.which("uvx") is not None:
            return ["uvx", "artpop-rust"]
    return parts


def run_artpop(
    bin_spec: str | list[str],
    artifact_dir: str,
    args: list[str],
    *,
    stream_stderr: bool = False,
) -> dict:
    prefix = bin_spec if isinstance(bin_spec, list) else resolve_artpop_cmd(bin_spec)
    cmd = prefix + ["--artifact-dir", artifact_dir] + args
    if stream_stderr:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None, text=True)
    else:
        res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"artpop-rust failed ({res.returncode}): {res.stdout}\n{res.stderr or ''}")
    return json.loads(res.stdout)


def extract_effarea_csvs(ecsv_path: str, out_dir: str) -> dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    waves = []
    cols = None
    data = {}
    with open(ecsv_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in s.split(",")]
            if cols is None:
                cols = parts
                for c in cols[1:]:
                    data[c] = []
                continue
            waves.append(float(parts[0]))
            for c, v in zip(cols[1:], parts[1:]):
                data[c].append(float(v))
    out = {}
    for flt in FILTERS:
        p = os.path.join(out_dir, f"Roman_WFI_{flt}.csv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("wave,trans\n")
            for w, a in zip(waves, data[flt]):
                f.write(f"{w:.4f},{a:.6f}\n")
        out[flt] = p
    return out


def default_artpop_home() -> str:
    return os.environ.get("ARTPOP_HOME") or os.path.join(os.path.expanduser("~"), ".artpop-rust")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch & import official NASA Roman WFI filters and PSFs for artpop-rust.")
    ap.add_argument("--out", default="./roman-kit", help="Output directory for downloaded NASA assets and manifest.")
    ap.add_argument("--artifact-dir", default=None, help="artpop-rust artifact store directory (default: $ARTPOP_ARTIFACT_DIR or ~/.artpop-rust/artifacts).")
    ap.add_argument("--data-dir", default=None, help="artpop-rust MIST data directory (default: $ARTPOP_DATA_DIR or ~/.artpop-rust/data).")
    ap.add_argument("--artpop-bin", default="artpop-rust", help="artpop-rust binary or command prefix (auto-falls back to 'uvx artpop-rust' if not on PATH).")
    ap.add_argument("--sca", type=int, default=2, choices=[2, 9, 18], help="SCA in basic GSFC PSF pack (2=center, 9/18=corners).")
    ap.add_argument("--fetch-mist", action="store_true", help="Also run `artpop-rust data fetch` for MIST v2.5 native AB Roman.")
    ap.add_argument("--skip-import", action="store_true", help="Download assets only; skip importing into artpop-rust.")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    filt_dir = os.path.join(out, "filters")
    psf_dir = os.path.join(out, "psf")
    home = default_artpop_home()
    art_dir = os.path.abspath(args.artifact_dir or os.environ.get("ARTPOP_ARTIFACT_DIR") or os.path.join(home, "artifacts"))
    data_dir = os.path.abspath(args.data_dir or os.environ.get("ARTPOP_DATA_DIR") or os.path.join(home, "data"))
    os.makedirs(filt_dir, exist_ok=True)
    os.makedirs(psf_dir, exist_ok=True)

    sca_tag = f"SCA{args.sca:02d}"
    eff_ecsv = os.path.join(filt_dir, f"Roman_effarea_v8_{sca_tag}_20240301.ecsv")
    zp_ecsv = os.path.join(filt_dir, "Roman_zeropoints_20240301.ecsv")
    download(f"{ROMAN_TECH_BASE}/EffectiveAreas/Roman_effarea_v8_{sca_tag}_20240301.ecsv", eff_ecsv)
    download(f"{ROMAN_TECH_BASE}/ZeroPoints/Roman_zeropoints_20240301.ecsv", zp_ecsv)
    download(f"{ROMAN_TECH_BASE}/ZodiacalLight/zodiacal_light.ecsv", os.path.join(filt_dir, "zodiacal_light.ecsv"))
    download(f"{ROMAN_TECH_BASE}/Backgrounds/internal_thermal_backgrounds.ecsv", os.path.join(filt_dir, "internal_thermal_backgrounds.ecsv"))

    curve_csvs = extract_effarea_csvs(eff_ecsv, os.path.join(filt_dir, "curves"))

    psf_zip = os.path.join(psf_dir, "psf_imaging_basic_K0V.zip")
    download(GSFC_PSF_ZIP, psf_zip)
    psf_fits = {}
    with zipfile.ZipFile(psf_zip) as zf:
        for flt in FILTERS:
            member = f"psf_imaging_basic_K0V/WFI_PSF_{flt}_{sca_tag}_x2048_y2048_j008mas_os8_K0V_o.fits"
            dest = os.path.join(psf_dir, os.path.basename(member))
            if not os.path.exists(dest):
                with zf.open(member) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
            psf_fits[flt] = dest

    summary = {"out_dir": out, "artifact_dir": art_dir, "data_dir": data_dir, "sca": sca_tag, "effective_area_ecsv": eff_ecsv, "zeropoints_ecsv": zp_ecsv, "psf_fits": psf_fits}

    if not args.skip_import:
        artpop_cmd = resolve_artpop_cmd(args.artpop_bin)
        import_req = {
            "schema_version": "1",
            "magnitude_system": "AB",
            "curves": [
                {
                    "name": flt,
                    "path": curve_csvs[flt],
                    "wavelength_unit": "um",
                    "transmission_kind": "effective_area_m2",
                }
                for flt in FILTERS
            ],
        }
        req_path = os.path.join(filt_dir, "import_filters.json")
        with open(req_path, "w", encoding="utf-8") as f:
            json.dump(import_req, f, indent=2)
        filt_res = run_artpop(artpop_cmd, art_dir, ["filters", "import", "--input", req_path])["result"]
        summary["filter_catalog_artifact_id"] = filt_res["catalog_artifact_id"]
        summary["ab_zero_points"] = {e["name"]: round(e["ab_zero_point"], 4) for e in filt_res["filters"]}

        det_ids, ov_ids = {}, {}
        for flt, fp in psf_fits.items():
            det_ids[flt] = run_artpop(
                artpop_cmd,
                art_dir,
                ["psf", "import", "--set", json.dumps({"path": fp, "extname": "DET_SAMP"}).replace('{"', 'fits={"'), "--set", "normalize=true"],
            )["result"]["psf_artifact_id"]
            ov_ids[flt] = run_artpop(
                artpop_cmd,
                art_dir,
                ["psf", "import", "--set", json.dumps({"path": fp, "extname": "OVERSAMP"}).replace('{"', 'fits={"'), "--set", "normalize=true"],
            )["result"]["psf_artifact_id"]
        summary["psf_det_samp_artifacts"] = det_ids
        summary["psf_oversamp_artifacts"] = ov_ids

        if args.fetch_mist:
            os.makedirs(data_dir, exist_ok=True)
            mist_res = run_artpop(
                artpop_cmd,
                art_dir,
                [
                    "--data-dir",
                    data_dir,
                    "data",
                    "fetch",
                    "--set",
                    "photometric_system=Roman",
                    "--set",
                    "rotation=0.4",
                    "--set",
                    "alpha_enhancements=[0.0,0.4]",
                ],
                stream_stderr=True,
            )["result"]
            summary["mist_dataset_id"] = mist_res["dataset_id"]
            summary["data_dir"] = data_dir

    manifest_path = os.path.join(out, "roman_kit_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
