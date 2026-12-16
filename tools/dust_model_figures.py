"""Make the figures in docs/DUST_MODEL.md from real artpop-rust runs.

Each figure comes from `dust.los-build` requests run in a throwaway artifact store. The one-pixel walkthrough also
repeats that pixel's line-of-sight sum in NumPy, independently of the Rust code, and checks the two agree.

    python tools/dust_model_figures.py [--exe target/release/artpop-rust] [--out docs/images]

Needs numpy and matplotlib (validation/requirements.txt). The figures with the GPU-sized example use
`backend: auto`, so they are faster with a `--features gpu` build; the CPU gives the same pictures.
"""

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LEVELS = [0.0, 0.25, 0.6, 1.0, 1.6, 2.4, 3.5, 5.0, 7.0, 10.0, 14.0]
DUST_PER_AV = 0.151  # Msun pc^-2 per mag of face-on A_V, the dust.los-build default


def ccm89(lam_um, r_v=3.1):
    """Cardelli, Clayton & Mathis (1989) A_lambda / A_V (infrared and optical branches)."""
    x = 1.0 / lam_um
    if x < 1.1:
        a, b = 0.574 * x**1.61, -0.527 * x**1.61
    else:
        y = x - 1.82
        a = 1 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4 + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7
        b = 1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4 - 0.62251 * y**5 + 5.30260 * y**6 - 2.09002 * y**7
    return a + b / r_v


BANDS = {"u": 0.355, "g": 0.475, "r": 0.622, "i": 0.763, "z": 0.905, "F106": 1.063, "F158": 1.577, "F184": 1.842, "K": 2.19}
RATIO = {b: ccm89(l) for b, l in BANDS.items()}


class Store:
    def __init__(self, exe):
        self.exe = exe
        self.dir = tempfile.mkdtemp(prefix="artpop-dust-figures-")
        self._index = None

    def call(self, op, req, tag):
        fn = os.path.join(self.dir, f"{tag}.json")
        with open(fn, "w") as f:
            json.dump({"schema_version": "1", **req}, f)
        r = subprocess.run([self.exe, "--artifact-dir", self.dir, "invoke", op, "--input", fn, "--format", "json"], capture_output=True, text=True)
        d = json.loads(r.stdout)
        if d["status"] != "completed":
            sys.exit(f"{tag}: {json.dumps(d.get('error'))}")
        self._index = None
        return d["result"]

    def array(self, artifact_id, name=None):
        if self._index is None:
            self._index = {}
            for p in glob.glob(os.path.join(self.dir, "**", "manifest.json"), recursive=True):
                with open(p) as f:
                    m = json.load(f)
                self._index[m["artifact_id"]] = (os.path.dirname(p), m)
        d, m = self._index[artifact_id]
        mem = next(x for x in m["members"] if name is None or x["name"] == name)
        dt = {"u8": np.uint8, "f64": "<f8", "f32": "<f4"}[mem["dtype"]]
        return np.fromfile(os.path.join(d, mem["file"]), dtype=dt).reshape(mem["shape"]), m["metadata"]


def full_fractions(store, map_id):
    """Per-pixel level fractions over the whole frame (pixels outside the stored rows are all at level 0)."""
    fr, meta = store.array(map_id, "fractions")
    f = np.zeros((meta["height"], meta["width"], len(meta["av_levels"])))
    f[..., 0] = 1.0
    f[meta["row_start"] : meta["row_start"] + meta["rows"]] = fr / 255.0
    return f, np.array(meta["av_levels"])


def mean_transmission(f, levels, ratio):
    return f @ (10.0 ** (-0.4 * levels * ratio))


# ------------------------------------------------------------------ figure 1: one pixel

WALK = {
    "geometry": {"width": 301, "height": 201, "pixel_scale_arcsec": 1.0},
    "distance": {"value": 10, "unit": "Mpc"},
    "inclination_deg": 80,
    "stars": [{"kind": "disk", "label": "disk", "scale_length_pc": 3000, "scale_height_pc": 300}],
    "dust": [{"kind": "exponential", "mass_msun": 2e7, "scale_length_pc": 4500, "scale_height_pc": 150, "turbulent": False}],
    "backend": "cpu",
}
WALK_PIXEL = (150 + 40, 100 - 4)  # (ix, iy): 1.9 kpc along the major axis, just on the near side of the lane


def walk_numpy(ix, iy, levels):
    """The same pixel summed in NumPy from the model's definition: emission and dust along the sight line, and the
    light of each step placed on the ladder at the A_V in front of the step's midpoint."""
    pc_per_as = 10e6 * math.pi / 648000
    a = lambda pc: pc / pc_per_as  # noqa: E731
    l_s, h_s, l_d, h_d = a(3000), a(300), a(4500), a(150)
    amp = 2e7 / (DUST_PER_AV * 2 * math.pi * 4500**2)  # face-on peak A_V: M = Sigma_per_AV * A0 * 2 pi l^2
    inc = math.radians(80)
    w, h = WALK["geometry"]["width"], WALK["geometry"]["height"]
    x, y = (ix - (w - 1) / 2) * 1.0, (iy - (h - 1) / 2) * 1.0
    d = np.linspace(40 * l_d, -40 * l_d, 400_001)  # front (towards the observer) to back
    ds = d[0] - d[1]
    yy, zz = y * math.cos(inc) - d * math.sin(inc), y * math.sin(inc) + d * math.cos(inc)
    r = np.hypot(x, yy)
    sech2 = lambda u: 1.0 / np.cosh(np.minimum(np.abs(u), 40.0)) ** 2  # noqa: E731
    dust = amp * np.exp(-r / l_d) * sech2(zz / h_d) / (2 * h_d)  # A_V per arcsec of path
    light = np.exp(-r / l_s) * sech2(zz / h_s)
    av_mid = np.cumsum(dust * ds) - 0.5 * dust * ds
    lv = np.asarray(levels)
    a_c = np.minimum(av_mid, lv[-1])
    j = np.clip(np.searchsorted(lv, a_c, side="right") - 1, 0, len(lv) - 2)
    t = np.clip((a_c - lv[j]) / (lv[j + 1] - lv[j]), 0, 1)
    frac = np.zeros(len(lv))
    np.add.at(frac, j, light * ds * (1 - t))
    np.add.at(frac, j + 1, light * ds * t)
    return d * pc_per_as / 1000.0, dust, light, av_mid, frac / frac.sum(), amp


def figure_pixel(store, out):
    res = store.call("dust.los-build", WALK, "walk")
    comp = res["components"][0]
    f, levels = full_fractions(store, comp["dust_map_artifact_id"])
    av_total, _ = store.array(res["av_total_image_artifact_id"])
    ix, iy = WALK_PIXEL
    tool = f[iy, ix]
    d_kpc, dust, light, av_mid, ours, amp = walk_numpy(ix, iy, levels)
    worst = np.abs(tool - ours).max()
    assert worst <= 1.5 / 255, f"walkthrough pixel disagrees with dust.los-build by {worst:.4f}"
    total = float(av_total[iy, ix])
    mean_av = float(tool @ levels)
    info = {"pixel": [ix, iy], "peak_face_on_av": amp, "derived_peak": res["derived"]["dust"][0]["peak_face_on_av"],
            "total_av": total, "numpy_total_av": float(av_mid[-1] + 0.5 * dust[-1] * (d_kpc[0] - d_kpc[1])), "mean_av": mean_av, "fractions_tool": tool.tolist(),
            "fractions_numpy": ours.tolist(), "max_difference": float(worst), "levels": levels.tolist()}

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
    a0 = ax[0, 0]
    im = a0.imshow(np.log10(np.maximum(av_total, 1e-3)), origin="lower", cmap="magma", vmin=-2, vmax=math.log10(av_total.max()))
    a0.plot(ix, iy, "o", mfc="none", mec="cyan", ms=10, mew=2)
    a0.set_title("(a) Total $A_V$ through the galaxy (log mag), i = 80°")
    a0.set_xlabel("x (pixel, 1″ = 48 pc)")
    a0.set_ylabel("y (pixel)")
    fig.colorbar(im, ax=a0, shrink=0.8)

    a1 = ax[0, 1]
    keep = (light > light.max() * 1e-4) | (dust > dust.max() * 1e-4)
    a1.plot(d_kpc[keep], light[keep] / light.max(), color="tab:orange", label="starlight emitted (normalized)")
    a1.plot(d_kpc[keep], dust[keep] / dust.max(), color="tab:brown", label="dust density (normalized)")
    a1.set_xlabel("depth along the sight line d (kpc; observer at +d)")
    a1.set_xlim(d_kpc[keep].max(), d_kpc[keep].min())
    a1.set_ylabel("relative density")
    tw = a1.twinx()
    tw.plot(d_kpc[keep], av_mid[keep], color="k", lw=2, label="$A_V$ in front of d")
    tw.set_ylabel("$A_V$ in front (mag)")
    a1.legend(loc="upper left", fontsize=8)
    tw.legend(loc="center left", fontsize=8)
    a1.set_title("(b) Along the sight line of the marked pixel")

    a2 = ax[1, 0]
    k = np.arange(len(levels))
    a2.bar(k, ours, color="tab:orange", alpha=0.7, label="NumPy sum (this script)")
    a2.plot(k, tool, "ks", ms=6, label="dust_map from dust.los-build")
    a2.set_xticks(k, [f"{v:g}" for v in levels])
    a2.set_xlabel("extinction level $A_{V,k}$ (mag)")
    a2.set_ylabel("fraction of the pixel's light $f_k$")
    a2.set_title(f"(c) The pixel's $A_V$ distribution (mean {mean_av:.2f}, total {total:.2f} mag)")
    a2.legend(fontsize=8)

    a3 = ax[1, 1]
    names = list(BANDS)
    lam = [BANDS[b] for b in names]
    mix = [float(tool @ 10 ** (-0.4 * levels * RATIO[b])) for b in names]
    a3.plot(lam, mix, "o-", color="tab:orange", label="ArtPop: $\\sum_k f_k 10^{-0.4 A_{V,k} A_\\lambda/A_V}$")
    a3.plot(lam, [10 ** (-0.4 * mean_av * RATIO[b]) for b in names], "s--", color="tab:blue", label=f"screen with the mean $A_V$ ({mean_av:.2f})")
    a3.plot(lam, [10 ** (-0.4 * total * RATIO[b]) for b in names], "^:", color="tab:gray", label=f"screen with the total $A_V$ ({total:.2f})")
    for b, x_, y_ in zip(names, lam, mix):
        a3.annotate(b, (x_, y_), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    a3.set_xscale("log")
    a3.set_xticks([0.4, 0.6, 1.0, 1.5, 2.0], ["0.4", "0.6", "1.0", "1.5", "2.0"])
    a3.minorticks_off()
    a3.set_xlabel("wavelength (µm), CCM89 with $R_V$ = 3.1")
    a3.set_ylabel("transmitted fraction of the pixel's light")
    a3.set_ylim(0, 1.05)
    a3.set_title("(d) Transmission of the same pixel by band")
    a3.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dust_pixel_walkthrough.png"), dpi=110)
    plt.close(fig)
    return info


# ------------------------------------------------------------------ figure 2: the shipped example

def example_request(store):
    r = subprocess.run([store.exe, "dust", "los-build", "--example"], capture_output=True, text=True, check=True)
    req = json.loads(r.stdout)
    req.pop("schema_version", None)
    return req


def figure_example(store, out):
    req = example_request(store)
    res = store.call("dust.los-build", req, "example")
    comps = {c["label"]: c for c in res["components"]}
    av_total, _ = store.array(res["av_total_image_artifact_id"])
    total = {"none": 0.0, "V": 0.0, "F184": 0.0}
    for c in comps.values():
        light, _ = store.array(c["light_image_artifact_id"])
        f, levels = full_fractions(store, c["dust_map_artifact_id"])
        total["none"] = total["none"] + light
        total["V"] = total["V"] + light * mean_transmission(f, levels, 1.0)
        total["F184"] = total["F184"] + light * mean_transmission(f, levels, RATIO["F184"])
    thin = comps["thin"]
    f, levels = full_fractions(store, thin["dust_map_artifact_id"])
    mean_av = f @ levels
    top = float(total["none"].max())
    lo = top * 10**-2.5
    panels = [
        (np.log10(np.maximum(av_total, 1e-2)), "magma", "(a) Total $A_V$ through the galaxy (log mag)"),
        (np.log10(np.maximum(mean_av, 1e-2)), "magma", "(b) Light-weighted mean $A_V$ of the thin disk's light (log mag)"),
        (np.log10(np.maximum(total["none"], lo) / top), "gray", "(c) Smooth light of bulge + thin + thick disks without dust (log, relative to the peak)"),
        (np.log10(np.maximum(total["V"], lo) / top), "gray", "(d) The same light dimmed in V by each component's distribution (log)"),
        (np.log10(np.maximum(total["F184"], lo) / top), "gray", "(e) The same light dimmed in Roman F184 (log)"),
    ]
    fig, ax = plt.subplots(len(panels), 1, figsize=(10, 2.05 * len(panels)), layout="constrained")
    for a, (img, cmap, title) in zip(ax, panels):
        img = img[90:310]  # the 1200 x 400 frame, cropped to the rows with light
        kw = {"vmin": -2.5, "vmax": 0.0} if cmap == "gray" else {"vmin": -2, "vmax": 2}
        im = a.imshow(img, origin="lower", cmap=cmap, **kw)
        a.set_title(title, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
        fig.colorbar(im, ax=a, fraction=0.025, pad=0.01)
    fig.savefig(os.path.join(out, "dust_example_maps.png"), dpi=100)
    plt.close(fig)
    return {"mean_v_transmission": {k: c["mean_v_transmission"] for k, c in comps.items()}, "backend": res["backend"]["kind"],
            "max_av": res["max_av_through_galaxy"], "dust_mass_in_frame": res["dust_mass_in_frame_msun"]}


# ------------------------------------------------------------------ figure 3: where the approximations matter

def edge_on(step_pc=None, inc=90.0):
    r = {"geometry": {"width": 501, "height": 51, "pixel_scale_arcsec": 1.0}, "distance": {"value": 10, "unit": "Mpc"}, "inclination_deg": inc,
         "stars": [{"kind": "disk", "label": "disk", "scale_length_pc": 1000, "scale_height_pc": 100}],
         "dust": [{"kind": "exponential", "mass_msun": 1e6, "scale_length_pc": 1000, "scale_height_pc": 100, "turbulent": False}],
         "backend": "cpu"}
    if step_pc is not None:
        r["step_pc"] = step_pc
    return r


def figure_limits(store, out):
    info = {}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))

    # (a) depth sampling
    steps = [25, 50, 100, 250, 500, 1000, 2000, 4000]
    mass, cav = [], []
    for s in steps:
        r = store.call("dust.los-build", edge_on(s), f"step{s}")
        av, _ = store.array(r["av_total_image_artifact_id"])
        mass.append(r["dust_mass_in_frame_msun"] / 1e6)
        cav.append(av[25, 250])
    r = store.call("dust.los-build", edge_on(None), "stepdefault")
    av, _ = store.array(r["av_total_image_artifact_id"])
    d_step = r["derived"]["step_arcsec"] * r["derived"]["pc_per_arcsec"]
    info["default_step_pc"] = d_step
    info["default_mass"], info["default_central_av"] = r["dust_mass_in_frame_msun"] / 1e6, float(av[25, 250])
    info["steps"] = dict(zip(steps, zip(mass, map(float, cav))))
    a = ax[0]
    a.plot(steps, mass, "o-", color="tab:brown", label="dust mass recovered / input")
    a.plot(steps, np.array(cav) / cav[0], "s-", color="k", label="central $A_V$ / 25 pc value")
    a.axvline(d_step, color="tab:blue", ls="--", label=f"default step at 90° ({d_step:.0f} pc)")
    a.set_xscale("log")
    a.set_xlabel("step along the sight line, step_pc (pc)")
    a.set_ylabel("ratio")
    a.set_title("(a) Depth sampling: edge-on disk, h = 100 pc, l = 1 kpc")
    a.legend(fontsize=8)

    # (b) finite ladder: the top level caps the extinction
    req = example_request(store)
    ladders = {"default (top 14 mag)": DEFAULT_LEVELS, "example (top 45 mag)": req["av_levels"],
               "reference (top 150 mag)": req["av_levels"] + [65.0, 90.0, 120.0, 150.0]}
    a = ax[1]
    col = 600
    info["ladder_f184"] = {}
    for (name, lv), style in zip(ladders.items(), ["--", "-", ":"]):
        rq = dict(req, av_levels=lv)
        r = store.call("dust.los-build", rq, "ladder" + str(len(lv)))
        thin = next(c for c in r["components"] if c["label"] == "thin")
        light, _ = store.array(thin["light_image_artifact_id"])
        f, levels = full_fractions(store, thin["dust_map_artifact_id"])
        tk = mean_transmission(f, levels, RATIO["F184"])
        rows = np.arange(150, 250)
        a.plot(rows - 199.5, tk[rows, col], style, lw=2, label=name)
        info["ladder_f184"][name] = float((light * tk).sum() / light.sum())
    a.set_xlabel("height above the midplane (pixel, 0.5″) on the minor axis")
    a.set_ylabel("thin-disk transmission in Roman F184")
    a.set_title("(b) Ladder top: midplane light behind > 14 mag")
    a.legend(fontsize=8)

    # (c) the linear split between two levels
    a = ax[2]
    lv = np.array(DEFAULT_LEVELS)
    av = np.linspace(0, 16, 1601)
    info["split_max_error"] = {}
    for b, c in [("u", "tab:purple"), ("g", "tab:green"), ("V", "k"), ("F184", "tab:red")]:
        ratio = 1.0 if b == "V" else RATIO[b]
        j = np.clip(np.searchsorted(lv, np.minimum(av, lv[-1]), side="right") - 1, 0, len(lv) - 2)
        t = np.clip((np.minimum(av, lv[-1]) - lv[j]) / (lv[j + 1] - lv[j]), 0, 1)
        tr = 10 ** (-0.4 * lv * ratio)
        ladder = (1 - t) * tr[j] + t * tr[j + 1]
        exact = 10 ** (-0.4 * av * ratio)
        err = ladder - exact
        a.plot(av, err, color=c, label=f"{b}")
        info["split_max_error"][b] = float(err[av <= 14].max())
    for v in lv:
        a.axvline(v, color="0.85", lw=0.6, zorder=0)
    a.set_xlabel("$A_V$ of a single emitting layer (mag)")
    a.set_ylabel("transmission error: ladder − exact")
    a.set_title("(c) Default ladder: light between two levels")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "dust_limitations.png"), dpi=105)
    plt.close(fig)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    exe = os.path.join(ROOT, "target", "release", "artpop-rust" + (".exe" if os.name == "nt" else ""))
    ap.add_argument("--exe", default=exe)
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "images"))
    ap.add_argument("--only", choices=["pixel", "example", "limits"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    store = Store(args.exe)
    info = {}
    for name, fn in [("pixel", figure_pixel), ("example", figure_example), ("limits", figure_limits)]:
        if args.only in (None, name):
            info[name] = fn(store, args.out)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
