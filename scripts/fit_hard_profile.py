#!/usr/bin/env python
"""
fit_hard_profile.py

Fit the hard-condition scene profile of the synthetic generator (hard_profile,
sensor and background sections of config/synthgen.yaml, lighting.anchor_irradiance)
to the empty-table frames of the cell's condition check, and score rendered frames
with the same check and with the box measure of the parts.

Only the frames taken for the condition check are used, never a trial frame or a
test image. --results is the sessions folder of the data record,
<record>/DTwinGP7-data/cell/sessions, and the script reads:
  e2-target-1/empty_table_check/empty_table.png and
  e2-target-2/empty_table_check/empty_table.png
      each the mean of 10 camera frames, empty table, hard condition;
  e2-target-2/empty_table_check/checked_regions.png
      the check overlay of that frame, whose untinted parts are camera values;
  e2-target-2/empty_table_check/earlier_checks/check_1.png and check_2.png
      the overlays of the two earlier checks of e2-target-2; the difference of two
      checks isolates the sensor noise;
  e2-std-2/empty_table_check/empty_table.png
      for one ratio only: the standard-condition check, which shows the white cards
      on the bare table whose colour the object colours of the config are measured
      against.
The e2-std-2 frame is stored with red and blue swapped (the yellow housing of the
emergency stop is blue in it); SWAPPED_RB lists it and read_rgb() swaps it back.

The fit needs one reference render, because every element of the static scene is a
flat Lambertian surface on (or just below) the table plane: none lights another, so
the scene-linear image is exactly albedo times irradiance. The light is fitted in
the nominal layout of the hard condition (nominal_light: one luminaire at the middle
of the far ranges, the overhead share at the geometric middle of its range): the
luminaire's irradiance comes from one render with all albedos 1, lit to irradiance
REF_IRRADIANCE at the card block's centre, and the uniform overhead adds its
radiance times the albedo on top. The fitted level, lighting.anchor_irradiance, is
the irradiance at that centre; the sampler spreads it over its layouts with
hard_profile.luminaire_lights, which keeps it there.

Steps (<record> is the folder the data record is unzipped into):
    python scripts/fit_hard_profile.py measure --results <record>/DTwinGP7-data/cell/sessions \\
        --criteria config/condition_check.yaml --out fit/measure.json
    # copy the geometry it prints into hard_profile, then:
    python scripts/fit_hard_profile.py reference --out fit/ref
    blenderproc run --custom-blender-path <blender> src/synthgen/render_blenderproc.py -- \\
        --scenes fit/ref/specs --out fit/ref/render --config fit/ref/reference.yaml --save-linear
    python scripts/fit_hard_profile.py fit --measure fit/measure.json --reference fit/ref/render \\
        --criteria config/condition_check.yaml --out fit/fitted.json
    python scripts/fit_hard_profile.py noise --measure fit/measure.json --fitted fit/fitted.json \\
        --out fit/noise.json
    # copy the fitted numbers into config/synthgen.yaml, render, then:
    python scripts/fit_hard_profile.py score --renders <render dir> --criteria ...
    # or, on a whole rendered set (no linear arrays needed; writes score.json, score.txt):
    python scripts/fit_hard_profile.py score --run data/synth/anchored_k1 \\
        --criteria config/condition_check.yaml --quiet

The fitted profile lives in config/synthgen.yaml; rendering needs none of this
script's inputs. Run on 05/11/2026 (Blender 4.2.1, BlenderProc 2.8.0): the fit
reproduces the card brightness and the median block colour of both parts of the
table to 0.1/255, and the noise of the sheet to 0.01.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.synthgen.hard_profile import (  # noqa: E402
    load_render_config, luminaire_lights, static_elements)
from src.synthgen.sensor_model import (  # noqa: E402
    LUMINANCE_709, apply_sensor, highpass_noise_std, linear_to_srgb, luma601, srgb_to_linear)

REF_IRRADIANCE = 1.0       # luminaire irradiance at the card block's centre in the reference render
CARD_MM = 48.0             # card side of the standard-condition frame (27_make_position_cards.py)
FRAMES = {"e2-target-1": "e2-target-1/empty_table_check/empty_table.png",
          "e2-target-2": "e2-target-2/empty_table_check/empty_table.png"}
# Frames stored with red and blue swapped: the yellow housing of the emergency stop
# shows blue in them. The data record keeps the swap of the standard-condition frame.
SWAPPED_RB = ("e2-std-2/empty_table_check/empty_table.png",)


def read_rgb(results: Path, rel: str) -> np.ndarray:
    """RGB frame (0-255) of the results folder, with the stored R/B swap undone."""
    import cv2

    bgr = cv2.imread(str(results / rel))
    if bgr is None:
        raise FileNotFoundError(results / rel)
    # cv2 reads BGR; a frame written with R and B swapped is RGB in that order.
    return (bgr if rel in SWAPPED_RB else bgr[..., ::-1]).copy()


def nominal_light(lit: dict, z_table: float) -> tuple[list[float], float]:
    """Nominal layout of the hard light: one luminaire at the middle of the far ranges
    and of the height range, and the overhead share at the geometric middle of its range."""
    centre = [float(np.mean(lit["far_luminaire_x_mm"])), float(np.mean(lit["far_luminaire_y_mm"])),
              float(z_table) + float(np.mean(lit["luminaire_height_mm"]))]
    return centre, float(np.sqrt(np.prod(lit["overhead_share_range"])))


# The cell's condition check (src/perception/condition_check.py)

def _blocks(img: np.ndarray, box, px: int, cut=None):
    """Mean colour of the px-square blocks of an area and which to keep (clear of cut)."""
    import cv2

    x0, x1, y0, y1 = (int(v) for v in box)
    nx, ny = (x1 - x0) // px, (y1 - y0) // px
    crop = img[y0:y0 + ny * px, x0:x0 + nx * px].astype(np.float32)
    means = cv2.resize(crop, (nx, ny), interpolation=cv2.INTER_AREA)
    xs, ys = x0 + px * np.arange(nx), y0 + px * np.arange(ny)
    keep = np.ones((ny, nx), bool)
    if cut is not None:
        cx0, cx1, cy0, cy1 = (int(v) for v in cut)
        keep &= ~(((xs + px > cx0) & (xs < cx1))[None, :] & ((ys + px > cy0) & (ys < cy1))[:, None])
    return means, keep


def condition_measure(rgb: np.ndarray, crit: dict) -> dict:
    """The cell's measure on an RGB frame (0-255): card brightness and, per part of the
    table, median green share, median brightness, share of bare blocks, and the
    per-channel median block colour (RGB) that the fit needs on top."""
    px = int(crit["hard"]["block_px"])
    cmeans, _ = _blocks(rgb, crit["cards"], px)
    cards = float(np.median(luma601(cmeans)))
    out = {"card_brightness": cards,
           "card_rgb": np.median(cmeans.reshape(-1, 3), axis=0).tolist(),
           "mean_brightness": float(rgb.astype(float).mean())}
    for area in ("upper_area", "lower_area"):
        means, keep = _blocks(rgb, crit[area], px, crit["cards"] if area == "upper_area" else None)
        m = means[keep]
        lum = luma601(m)
        out[area] = {"green_share": float(np.median(m[:, 1] / (m.sum(axis=1) + 1e-6))),
                     "brightness": float(np.median(lum)),
                     "bare_share": float((lum > float(crit["hard"]["bare_relative_brightness"]) * cards).mean()),
                     "rgb": np.median(m, axis=0).tolist()}
    return out


def judge_hard(m: dict, crit: dict) -> list[str]:
    """Why the frame is not the hard condition; empty when it is (condition_check.judge_hard)."""
    hard = crit["hard"]
    lo, hi = (float(v) for v in hard["luminance"])
    problems = []
    for area in ("upper_area", "lower_area"):
        a = m[area]
        if a["bare_share"] > float(hard["max_bare_share"]):
            problems.append(f"{area}: bare table")
        if a["green_share"] < float(hard["min_green_share"][area]):
            problems.append(f"{area}: green share {a['green_share']:.3f}")
        if not lo <= a["brightness"] <= hi:
            problems.append(f"{area}: brightness {a['brightness']:.1f}")
    return problems


# Camera geometry

class Camera:
    """Pinhole camera of the calibration (the hand-eye fit solved with zero distortion)."""

    def __init__(self, T_BC: np.ndarray, intr: dict, z_mm: float) -> None:
        self.T, self.z = np.asarray(T_BC, float), float(z_mm)
        self.fx, self.fy, self.cx, self.cy = (float(intr[k]) for k in ("fx", "fy", "ppx", "ppy"))

    def to_table(self, u: float, v: float, dz: float = 0.0) -> np.ndarray:
        d = self.T[:3, :3] @ np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        s = (self.z + dz - self.T[2, 3]) / d[2]
        return self.T[:3, 3] + s * d

    def to_image(self, p) -> np.ndarray:
        pc = self.T[:3, :3].T @ (np.asarray(p, float) - self.T[:3, 3])
        return np.array([self.fx * pc[0] / pc[2] + self.cx, self.fy * pc[1] / pc[2] + self.cy])


def _robust_line(t, s) -> np.ndarray:
    t, s = np.asarray(t, float), np.asarray(s, float)
    keep = np.ones(len(t), bool)
    for _ in range(5):
        c = np.polyfit(t[keep], s[keep], 1)
        r = s - np.polyval(c, t)
        keep = np.abs(r) < 3.0 * (1.4826 * np.median(np.abs(r[keep])) + 0.3)
    return c


def _edge(profile: np.ndarray, lo: int, hi: int) -> tuple[float, float]:
    """Sub-pixel position of the steepest step of a 1-D profile within [lo, hi)."""
    g = np.abs(np.gradient(profile))[lo:hi]
    i = int(np.argmax(g))
    d = 0.0
    if 0 < i < len(g) - 1:
        den = g[i - 1] - 2 * g[i] + g[i + 1]
        d = 0.5 * (g[i - 1] - g[i + 1]) / den if den != 0 else 0.0
    return lo + i + d, float(g.max())


def measure_geometry(rgb: np.ndarray, cam: Camera) -> dict:
    """Table edges, black strip and card columns of one empty-table frame, base frame mm."""
    import cv2

    lum = cv2.GaussianBlur(luma601(rgb.astype(np.float32)).astype(np.float32), (0, 0), 1.2)
    lines = {}
    for name, ts, lo, hi, along_rows in (("left", range(30, 715, 5), 186, 214, True),
                                         ("right", range(30, 715, 5), 1094, 1116, True),
                                         ("near", range(240, 1080, 10), 4, 32, False)):
        t_ok, s_ok = [], []
        for t in ts:
            pos, gmax = _edge(lum[t, :] if along_rows else lum[:, t], lo, hi)
            if gmax > 2.0:
                t_ok.append(t)
                s_ok.append(pos)
        lines[name] = _robust_line(t_ok, s_ok)
    # The strip: per column, the dark band between the two sheet levels; its centre
    # is the middle of the two half-depth crossings.
    us, centres, widths = [], [], []
    for u in range(240, 1080, 20):
        col = cv2.GaussianBlur(lum[:, u].reshape(-1, 1), (1, 5), 1.0).ravel()
        seg = col[450:500]
        i = int(np.argmin(seg))
        top_lvl, bot_lvl = np.median(col[430:455]), np.median(col[490:515])
        top = 450 + np.where(seg[:i + 1] >= 0.5 * (top_lvl + seg[i]))[0].max()
        bot = 450 + i + np.where(seg[i:] >= 0.5 * (bot_lvl + seg[i]))[0].min()
        us.append(u)
        centres.append(0.5 * (top + bot))
        widths.append(bot - top)
    strip_line = np.polyfit(us, centres, 1)
    strip_px = float(np.median(widths))
    # Card columns: connected bright components inside the card block.
    thr = 0.5 * (np.median(lum[240:380, 450:820]) + np.median(lum[150:200, 450:820]))
    m = (lum > thr).astype(np.uint8)
    m[:200], m[410:], m[:, :420], m[:, 860:] = 0, 0, 0, 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    cols = []
    for i in range(1, n):
        x0, y0, w, h, area = st[i]
        if area < 2000 or w > 70:           # merged neighbours give no clean width
            continue
        mm = lab == i
        occ_u, occ_v = mm[y0 + 10:y0 + h - 10].mean(0), mm[:, x0 + 8:x0 + w - 8].mean(1)
        uL, uR = np.where(occ_u > 0.5)[0][[0, -1]] + np.array([-0.5, 0.5])
        vT, vB = np.where(occ_v > 0.5)[0][[0, -1]] + np.array([-0.5, 0.5])
        c = [cam.to_table(u, v, 0.2) for u, v in ((uL, vT), (uR, vT), (uL, vB), (uR, vB))]
        cols.append({"width_y_mm": 0.5 * ((c[1][1] - c[0][1]) + (c[3][1] - c[2][1])),
                     "length_x_mm": 0.5 * ((c[2][0] - c[0][0]) + (c[3][0] - c[1][0])),
                     "centre_mm": (0.25 * sum(c))[:2].tolist()})

    # Table corners on the table plane: the near edge meets the left and right edges;
    # the far corners lie 100 mm beyond the bottom image row (the far edge is not seen).
    def pt_left(v):
        return cam.to_table(np.polyval(lines["left"], v), v)

    def pt_right(v):
        return cam.to_table(np.polyval(lines["right"], v), v)

    def pt_near(u):
        return cam.to_table(u, np.polyval(lines["near"], u))

    def intersect(p1, p2, q1, q2):
        a = np.array([[p2[0] - p1[0], -(q2[0] - q1[0])], [p2[1] - p1[1], -(q2[1] - q1[1])]])
        t = np.linalg.solve(a, np.array([q1[0] - p1[0], q1[1] - p1[1]]))[0]
        return p1[:2] + t * (p2[:2] - p1[:2])

    nl = intersect(pt_left(40), pt_left(700), pt_near(260), pt_near(1060))
    nr = intersect(pt_right(40), pt_right(700), pt_near(260), pt_near(1060))
    far_x = cam.to_table(640, 719)[0] + 100.0
    fl = intersect(pt_left(40), pt_left(700), np.array([far_x, -2000.0]), np.array([far_x, 2000.0]))
    fr = intersect(pt_right(40), pt_right(700), np.array([far_x, -2000.0]), np.array([far_x, 2000.0]))
    s0 = cam.to_table(240, np.polyval(strip_line, 240))
    s1 = cam.to_table(1040, np.polyval(strip_line, 1040))
    sc = cam.to_table(640, np.polyval(strip_line, 640))
    width_mm = float(cam.to_table(640, np.polyval(strip_line, 640) + strip_px / 2)[0]
                     - cam.to_table(640, np.polyval(strip_line, 640) - strip_px / 2)[0])
    return {"table_corners_mm": [p.tolist() for p in (nl, nr, fr, fl)],
            "strip_centre_line_mm": [s0[:2].tolist(), s1[:2].tolist()], "strip_centre_mm": sc[:2].tolist(),
            "strip_width_mm": width_mm, "strip_line_px": strip_line.tolist(),
            "edge_lines_px": {k: v.tolist() for k, v in lines.items()}, "card_columns": cols}


# Appearance targets

def region_masks(shape, geo: dict) -> dict[str, np.ndarray]:
    """Image regions of the strip core and of the three surround sides."""
    h, w = shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    left = np.polyval(geo["edge_lines_px"]["left"], vv)
    right = np.polyval(geo["edge_lines_px"]["right"], vv)
    near = np.polyval(geo["edge_lines_px"]["near"], uu)
    strip = np.polyval(geo["strip_line_px"], uu)
    return {"strip": (np.abs(vv - strip) <= 2.0) & (uu >= 240) & (uu <= 1040),
            "surround_left": uu < left - 8,
            "surround_right": uu > right + 8,
            "surround_near": (vv < near - 4) & (uu > left + 8) & (uu < right - 8),
            "surround_all": (uu < left - 8) | (uu > right + 8) | ((vv < near - 4) & (uu > left) & (uu < right))}


def appearance(rgb: np.ndarray, crit: dict, masks: dict) -> dict:
    """Condition measures plus the median colour of the strip core and surround sides."""
    out = condition_measure(rgb, crit)
    for name in ("strip", "surround_left", "surround_right", "surround_near", "surround_all"):
        out[name] = np.median(rgb[masks[name]].astype(float), axis=0).tolist()
    return out


def lin_mean(values: list) -> list[float]:
    """Mean of sRGB 0-255 colours taken in linear light, returned as sRGB 0-255."""
    lin = np.mean([srgb_to_linear(np.asarray(v, float) / 255.0) for v in values], axis=0)
    return (linear_to_srgb(lin) * 255.0).tolist()


def card_ratio_standard(rgb: np.ndarray, cam: Camera, cards: list) -> tuple[list, list]:
    """Linear colour of the cards over the bare table on the standard-condition frame.

    Each card is read inside a 36 mm square around its centre (the 48 mm card less
    its cut border), the table on the bare top above and beside the card block.
    """
    lin = srgb_to_linear(rgb.astype(float) / 255.0)
    card_means = []
    for _, x, y in cards:
        u0, v0 = cam.to_image([x - 18.0, y - 18.0, cam.z + 0.2])
        u1, v1 = cam.to_image([x + 18.0, y + 18.0, cam.z + 0.2])
        ua, ub = sorted((int(round(u0)), int(round(u1))))
        va, vb = sorted((int(round(v0)), int(round(v1))))
        card_means.append(lin[va:vb, ua:ub].reshape(-1, 3).mean(axis=0))
    card = np.median(card_means, axis=0)
    table = np.median(np.concatenate([lin[60:200, 450:820].reshape(-1, 3),
                                      lin[150:450, 850:1050].reshape(-1, 3)]), axis=0)
    return (card / table).tolist(), (linear_to_srgb(card) * 255).tolist()


def noise_targets(results: Path, crit: dict) -> dict:
    """Single-frame sensor noise from the difference of two condition checks.

    Each check is the mean of 10 frames, so its noise is the camera's over sqrt(10),
    plus the texture of the sheet, which does not average out. The difference of two
    checks taken 10 s apart cancels the texture; half its variance, less the 8-bit
    rounding, times 10, is the variance of one frame. Only pixels that the overlay
    left untinted and that are flat in the raw frame are used, binned by brightness.
    """
    import cv2

    raw = cv2.imread(str(results / FRAMES["e2-target-2"])).astype(np.float32)[..., ::-1]
    ov3 = cv2.imread(str(results / "e2-target-2/empty_table_check/checked_regions.png")
                     ).astype(np.float32)[..., ::-1]
    untinted = np.all(ov3 == raw, axis=-1)
    l3 = luma601(raw).astype(np.float32)
    hp = lambda img: img - cv2.blur(img, (7, 7))             # noqa: E731
    flat = cv2.erode((np.abs(hp(l3)) < 2.5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    q = float(np.sum(np.array([0.299, 0.587, 0.114]) ** 2) / 12.0) * 48.0 / 49.0
    bins = {"sheet": (15.0, 30.0), "cards": (100.0, 125.0)}
    out = {b: [] for b in bins}
    acorr = []
    for name in ("check_1", "check_2"):
        ov = cv2.imread(str(results / f"e2-target-2/empty_table_check/earlier_checks/{name}.png")
                        ).astype(np.float32)[..., ::-1]
        ok = untinted & np.all(np.abs(ov - raw) < 15, axis=-1)
        ok = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & flat
        d = hp((luma601(ov) - l3).astype(np.float32))
        for b, (lo, hi) in bins.items():
            m = ok & (l3 >= lo) & (l3 < hi)
            out[b].append((float(np.median(l3[m])), float(np.sqrt(10.0 * (d[m].var() / 2.0 - q)))))
        # Lag-1 correlation of the noise itself: the rounding of the two checks adds
        # white variance q to the difference, which dilutes the measured correlation.
        dm = np.where(ok, d, 0.0)
        okf = ok.astype(float)
        num = (dm[:, :-1] * dm[:, 1:]).sum() / (okf[:, :-1] * okf[:, 1:]).sum()
        acorr.append(float(num / (d[ok].var() - 2.0 * q)))
    return {"levels": {b: [float(np.mean([v[0] for v in out[b]])), float(np.mean([v[1] for v in out[b]]))]
                       for b in bins},
            "acorr_lag1": float(np.mean(acorr))}


def cmd_measure(args) -> int:
    import yaml

    results = Path(args.results)
    crit = yaml.safe_load(open(args.criteria, encoding="utf-8"))
    T_BC = np.load(PROJECT_ROOT / "config/calibration/T_base_camera.npy")
    syn = yaml.safe_load(open(PROJECT_ROOT / "config/synthgen.yaml", encoding="utf-8"))
    cam = Camera(T_BC, syn["camera"]["intrinsics"], syn["objects"]["table_z_mm"])
    frames = {k: read_rgb(results, p) for k, p in FRAMES.items()}
    geo = {k: measure_geometry(f, cam) for k, f in frames.items()}
    g = geo["e2-target-2"]
    masks = region_masks(frames["e2-target-2"].shape, g)
    app = {k: appearance(f, crit, masks) for k, f in frames.items()}
    from src.synthgen.hard_profile import read_cards
    cards = read_cards(PROJECT_ROOT / "config/pose_lists/hard_v2.csv.cards.txt")
    std = read_rgb(results, "e2-std-2/empty_table_check/empty_table.png")
    ratio, card_std = card_ratio_standard(std, cam, cards)
    out = {"geometry": geo, "appearance": app, "card_over_table_standard": ratio,
           "card_standard_srgb": card_std, "noise": noise_targets(results, crit)}
    cols = [c for gg in geo.values() for c in gg["card_columns"]]
    out["card_size_mm"] = [float(np.median([c["length_x_mm"] for c in cols])),
                           float(np.median([c["width_y_mm"] for c in cols]))]
    out["card_centre_x_mm"] = float(np.median([c["centre_mm"][0] for c in cols]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k in FRAMES:
        a = app[k]
        print(f"{k}: cards {a['card_brightness']:.1f}  upper {a['upper_area']['green_share']:.3f}/"
              f"{a['upper_area']['brightness']:.1f}  lower {a['lower_area']['green_share']:.3f}/"
              f"{a['lower_area']['brightness']:.1f}  strip {np.round(a['strip'], 1)}")
        print(f"  table corners {np.round(geo[k]['table_corners_mm'], 1).tolist()}")
        print(f"  strip {np.round(geo[k]['strip_centre_line_mm'], 1).tolist()} width {geo[k]['strip_width_mm']:.1f}")
    print(f"cards {np.round(out['card_size_mm'], 1)} mm, centre x {out['card_centre_x_mm']:.1f}; "
          f"card/table (standard, linear) {np.round(ratio, 3)}; noise {out['noise']}")
    return 0


def cmd_reference(args) -> int:
    """Spec and config of the reference render: every albedo 1, the nominal luminaire
    lighting the card block's centre to REF_IRRADIANCE, no overhead, no sensor effects."""
    import yaml

    out = Path(args.out)
    (out / "specs").mkdir(parents=True, exist_ok=True)
    syn = yaml.safe_load(open(PROJECT_ROOT / "config/synthgen.yaml", encoding="utf-8"))
    prof = syn["hard_profile"]
    prof["table"]["lower_sheet_ratio"] = [1.0, 1.0, 1.0]
    prof["strip"]["albedo_rgb"] = [1.0, 1.0, 1.0]
    prof["cards"]["albedo_rgb"] = [1.0, 1.0, 1.0]
    for side in ("left", "right", "near"):
        prof["surround"][f"{side}_albedo_rgb"] = [1.0, 1.0, 1.0]
    syn["sensor"].update({"gain": 1.0, "white_balance_rgb": [1.0, 1.0, 1.0],
                          "shot_noise": 0.0, "read_noise": 0.0})
    (out / "reference.yaml").write_text(yaml.safe_dump(syn, sort_keys=False), encoding="utf-8")
    T_BC = np.load(PROJECT_ROOT / "config/calibration/T_base_camera.npy")
    lit = syn["lighting"]
    z = float(syn["objects"]["table_z_mm"])
    centre, _ = nominal_light(lit, z)
    lights, _ = luminaire_lights([centre], [1.0], 0.0, REF_IRRADIANCE, [lit["anchor_color_temp_k"]],
                                 lit["overhead_tint_rgb"], lit["luminaire_size_mm"],
                                 [*lit["reference_point_mm"], z])
    spec = {"spec_version": 3, "index": 0, "seed": 0, "mode": "reference",
            "camera": {"T_BC_mm": T_BC.tolist(), "intrinsics": syn["camera"]["intrinsics"]},
            "lights": lights,
            "environment": {"overhead_share": 0.0, "radiance_rgb": [0.0, 0.0, 0.0]},
            "background": {"kind": "plane", "z_mm": syn["objects"]["table_z_mm"],
                           "albedo_rgb": [1.0, 1.0, 1.0], "roughness": 1.0},
            "objects": [], "distractors": []}
    (out / "specs" / "scene_000000.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"wrote {out / 'specs'} and {out / 'reference.yaml'}")
    return 0


def element_map(cfg: dict, shape, cam: Camera) -> dict[str, np.ndarray]:
    """Which static element each pixel sees, by ray-casting the profile's polygons."""
    from matplotlib.path import Path as MplPath

    h, w = shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    rays = np.stack([(uu - cam.cx) / cam.fx, (vv - cam.cy) / cam.fy, np.ones_like(uu, float)], -1)
    d = rays @ cam.T[:3, :3].T
    els = static_elements(cfg, [1.0, 1.0, 1.0], cfg["table_z_mm"])
    owner = np.full((h, w), -1, int)
    best = np.full((h, w), -np.inf)
    for k, el in enumerate(els):
        s = (el["z_mm"] - cam.T[2, 3]) / d[..., 2]
        xy = cam.T[:2, 3] + s[..., None] * d[..., :2]
        inside = MplPath(np.asarray(el["polygon_mm"])).contains_points(xy.reshape(-1, 2)).reshape(h, w)
        top = inside & (el["z_mm"] > best)
        owner[top], best[top] = k, el["z_mm"]
    return {el["name"]: owner == k for k, el in enumerate(els)}


def cmd_fit(args) -> int:
    import yaml
    from scipy.optimize import brentq

    meas = json.loads(Path(args.measure).read_text(encoding="utf-8"))
    crit = yaml.safe_load(open(args.criteria, encoding="utf-8"))
    cfg = load_render_config(PROJECT_ROOT / "config/synthgen.yaml")
    syn = yaml.safe_load(open(PROJECT_ROOT / "config/synthgen.yaml", encoding="utf-8"))
    I_l = np.load(Path(args.reference) / "frame_000000_linear.npy").astype(np.float64)
    T_BC = np.load(PROJECT_ROOT / "config/calibration/T_base_camera.npy")
    cam = Camera(T_BC, syn["camera"]["intrinsics"], cfg["table_z_mm"])
    owner = element_map(cfg, I_l.shape, cam)
    masks = region_masks(I_l.shape, meas["geometry"]["e2-target-2"])
    app = meas["appearance"]
    # Targets: the two sessions averaged in linear light.
    tgt = {"card_rgb": lin_mean([a["card_rgb"] for a in app.values()]),
           "upper": lin_mean([a["upper_area"]["rgb"] for a in app.values()]),
           "lower": lin_mean([a["lower_area"]["rgb"] for a in app.values()]),
           "strip": lin_mean([a["strip"] for a in app.values()]),
           "surround_all": lin_mean([a["surround_all"] for a in app.values()])}
    for side in ("left", "right", "near"):
        tgt[side] = lin_mean([a[f"surround_{side}"] for a in app.values()])
    tgt_card_l = float(luma601(np.asarray(tgt["card_rgb"])))
    # The card in the albedo scale of the object colours: the bare standard table
    # (background.standard_table_rgb) times the card/table ratio of the standard check.
    rho_card = (srgb_to_linear(np.asarray(syn["background"]["standard_table_rgb"]))
                * np.asarray(meas["card_over_table_standard"]))

    names = list(owner)
    rho = {n: np.ones(3) for n in names}
    for n in names:
        if n.startswith("card_"):
            rho[n] = rho_card.copy()
    # The nominal light: the luminaire carries 1 - share of the level at the card
    # block's centre, the uniform overhead the share, as radiance level * share / pi
    # in its tint of unit luminance.
    lit = syn["lighting"]
    _, share = nominal_light(lit, cfg["table_z_mm"])
    tint = np.asarray(lit["overhead_tint_rgb"], dtype=float)
    tint = tint / float(LUMINANCE_709 @ tint)
    # Check of the area-light convention (hard_profile.area_light_power): the card at
    # the reference point is lit to REF_IRRADIANCE, so an albedo of 1 renders at 1 / pi.
    at_ref = float(np.median(I_l[owner["card_04"]] @ LUMINANCE_709))
    print(f"reference render: card_04 at {at_ref:.4f}, {at_ref * np.pi / REF_IRRADIANCE:.3f} x the "
          f"irradiance it was lit to (over 1/pi)")
    level, wb = 1.0, np.ones(3)

    def light(lv):
        return lv * ((1.0 - share) * I_l / REF_IRRADIANCE + share / np.pi * tint)

    def image(lv, wbg, albedo):
        alb = np.zeros(I_l.shape)
        for n in names:
            alb[owner[n]] = albedo[n]
        return linear_to_srgb(alb * light(lv) * wbg) * 255.0

    def set_part(prefix, rgb):
        for n in names:
            if n == prefix or (prefix == "card" and n.startswith("card_")):
                rho[n] = np.asarray(rgb, float)

    sides = {"left": "surround_left", "right": "surround_right", "near": "surround_near"}
    for it in range(4):
        # Light level from the card brightness of the check, white balance from the card colour.
        f = lambda v: condition_measure(image(v, wb, rho), crit)["card_brightness"] - tgt_card_l  # noqa: E731
        level = brentq(f, 1e-4, 1e3, xtol=1e-7)
        m = condition_measure(image(level, wb, rho), crit)
        got = srgb_to_linear(np.asarray(m["card_rgb"]) / 255.0)
        want = srgb_to_linear(np.asarray(tgt["card_rgb"]) / 255.0)
        wb = wb * (want / got) / (want / got)[1]
        # Albedos, channel by channel, so the median block colour of each part matches.
        for part, key, area in (("sheet_upper", "upper", "upper_area"), ("sheet_lower", "lower", "lower_area")):
            for c in range(3):
                def g(a, part=part, c=c, area=area, key=key):
                    r = rho[part].copy()
                    r[c] = a
                    alb = dict(rho)
                    alb[part] = r
                    return condition_measure(image(level, wb, alb), crit)[area]["rgb"][c] - tgt[key][c]
                rho[part][c] = brentq(g, 1e-5, 1.0, xtol=1e-7)
        for part, key, mask in [("strip", "strip", masks["strip"])] + \
                [(f"surround_{s}", s, masks[v]) for s, v in sides.items()]:
            for c in range(3):
                def h(a, part=part, c=c, key=key, mask=mask):
                    alb = dict(rho)
                    r = rho[part].copy()
                    r[c] = a
                    alb[part] = r
                    return float(np.median(image(level, wb, alb)[..., c][mask])) - tgt[key][c]
                lo, hi = h(1e-5), h(1.0)
                rho[part][c] = 1e-5 if lo > 0 else (1.0 if hi < 0 else brentq(h, 1e-5, 1.0, xtol=1e-7))
        print(f"iteration {it}: level {level:.4f}, wb {np.round(wb, 4)}")

    final = image(level, wb, rho)
    m = condition_measure(final, crit)
    to_srgb = lambda r: [round(float(v), 4) for v in linear_to_srgb(r)]   # noqa: E731
    fitted = {
        "lighting.anchor_irradiance": round(level, 4),
        "background.anchor_albedo_rgb": to_srgb(rho["sheet_upper"]),
        "hard_profile.table.lower_sheet_ratio": [round(float(v), 4) for v in rho["sheet_lower"] / rho["sheet_upper"]],
        "hard_profile.strip.albedo_rgb": to_srgb(rho["strip"]),
        "hard_profile.cards.albedo_rgb": to_srgb(rho_card),
        **{f"hard_profile.surround.{s}_albedo_rgb": to_srgb(rho[f"surround_{s}"]) for s in sides},
        "sensor.white_balance_rgb": [round(float(v), 4) for v in wb],
    }
    print(json.dumps(fitted, indent=1))
    print("fitted frame (no noise):", json.dumps({k: m[k] for k in ("card_brightness", "upper_area", "lower_area")}))
    print("targets: cards %.1f, upper %s, lower %s" % (tgt_card_l, np.round(tgt["upper"], 1), np.round(tgt["lower"], 1)))
    # Linear colour (before the white balance) of the two noise levels: the upper sheet
    # and a card, as the fitted profile renders them.
    lin_of = lambda part: np.median((rho[part] * light(level))[owner[part]], axis=0)  # noqa: E731
    levels = {"sheet": lin_of("sheet_upper").tolist(), "cards": lin_of("card_04").tolist()}
    Path(args.out).write_text(json.dumps({"fitted": fitted, "targets": tgt, "noise_levels_linear": levels},
                                         indent=1), encoding="utf-8")
    return 0


def cmd_noise(args) -> int:
    """Sensor noise: grain from the lag-1 correlation, then the shot noise that gives the
    sheet of the fitted profile the single-frame noise of the condition checks.

    The sheet is the brightness of the hard condition, so the noise is matched there.
    A free read-noise term does not help: fitted jointly on the sheet and the cards it
    goes to zero, because the real noise does not fall towards the shadows (2.13 at
    luma 23, 2.37 at 111) while sRGB-encoded photon noise is almost flat; the card
    level is then reported, not matched. Every trial uses the same random field
    (common random numbers), so the search sees a smooth function."""
    import cv2
    from scipy.optimize import brentq

    noise = json.loads(Path(args.measure).read_text(encoding="utf-8"))["noise"]
    fit = json.loads(Path(args.fitted).read_text(encoding="utf-8"))
    wb = fit["fitted"]["sensor.white_balance_rgb"]
    levels = fit["noise_levels_linear"]

    def lag1(sigma):
        sensor = {"gain": 1.0, "white_balance_rgb": [1, 1, 1], "shot_noise": 0.0,
                  "read_noise": 1e-4, "grain_sigma_px": sigma}
        img = apply_sensor(np.full((300, 300, 3), 0.2), sensor, np.random.default_rng(0)).astype(np.float32)
        lum = luma601(img).astype(np.float32)
        hp = (lum - cv2.blur(lum, (7, 7)))[4:-4, 4:-4]
        hp = hp - hp.mean()
        return float((hp[:, :-1] * hp[:, 1:]).mean() / hp.var())

    sigma = brentq(lambda s: lag1(s) - noise["acorr_lag1"], 0.3, 3.0, xtol=1e-3)

    def std_at(name, a, gain=1.0):
        sensor = {"gain": gain, "white_balance_rgb": wb, "shot_noise": a, "read_noise": 0.0,
                  "grain_sigma_px": sigma}
        img = apply_sensor(np.broadcast_to(np.asarray(levels[name]), (300, 300, 3)), sensor,
                           np.random.default_rng(1))
        return highpass_noise_std(luma601(img)), float(np.median(luma601(img)))

    a = brentq(lambda a: std_at("sheet", a)[0] - noise["levels"]["sheet"][1], 1e-6, 1e-2, xtol=1e-8)
    out = {"sensor.grain_sigma_px": round(float(sigma), 3), "sensor.shot_noise": float(f"{a:.3g}"),
           "sensor.read_noise": 0.0, "targets": noise,
           "model": {name: [round(v, 2) for v in std_at(name, a)] for name in levels}}
    print(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def class_brightness(rgb: np.ndarray, inst: np.ndarray, meta: dict) -> dict[str, list[float]]:
    """Median luma inside each labelled instance (eroded 2 px), by class id."""
    import cv2

    out: dict[str, list[float]] = {}
    lum = luma601(rgb.astype(float))
    for k, cls in meta["instances"].items():
        m = cv2.erode((inst == int(k)).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if m.sum() >= 50:
            out.setdefault(str(cls), []).append(float(np.median(lum[m])))
    return out


def top_box_ratios(rgb: np.ndarray, inst: np.ndarray, meta: dict, spec: dict,
                   sizes: dict) -> list[tuple[str, float]]:
    """Box measure of the parts, as the real validation frames are measured.

    Linear luminance (Rec. 709 of the linearised frame), median of the 16 px box at the
    projected centre of each part's top face, over the median of the bare upper sheet
    (rows 30-455, columns 230-1080, without the card block and without the parts
    dilated 25 px). A support with a part on it, or a box that the part's own
    instance does not fill to 80%, is not measured.
    """
    import cv2

    lum = srgb_to_linear(rgb.astype(float) / 255.0) @ LUMINANCE_709
    labelled = [int(k) for k in meta["instances"]]
    parts = cv2.dilate(np.isin(inst, labelled).astype(np.uint8), np.ones((51, 51), np.uint8)).astype(bool)
    upper = np.zeros(lum.shape, bool)
    upper[30:455, 230:1080] = True
    upper[220:400, 430:845] = False
    ref = float(np.median(lum[upper & ~parts]))
    cam = spec["camera"]
    T = np.asarray(cam["T_BC_mm"], dtype=float)
    intr = cam["intrinsics"]
    supports = {o["stack_on_index"] for o in spec["objects"] if "stack_on_index" in o}
    out = []
    for k, o in enumerate(spec["objects"]):
        if k in supports:
            continue
        top = np.array([o["xyz_mm"][0], o["xyz_mm"][1], o["xyz_mm"][2] + sizes[o["mesh"]][2]])
        pc = T[:3, :3].T @ (top - T[:3, 3])
        u = intr["fx"] * pc[0] / pc[2] + intr["ppx"]
        v = intr["fy"] * pc[1] / pc[2] + intr["ppy"]
        u0, v0 = int(round(u)) - 8, int(round(v)) - 8
        if u0 < 0 or v0 < 0 or u0 + 17 > lum.shape[1] or v0 + 17 > lum.shape[0]:
            continue
        ids = inst[v0:v0 + 17, u0:u0 + 17].ravel()
        vals, counts = np.unique(ids, return_counts=True)
        own = int(vals[np.argmax(counts)])
        if counts.max() < 0.8 * ids.size or meta["instances"].get(str(own)) != int(o["class_id"]):
            continue
        out.append((o["class_name"], float(np.median(lum[v0:v0 + 17, u0:u0 + 17])) / ref))
    return out


# Sheet patches of the noise measure (rows, columns), clear of the cards and the strip.
NOISE_PATCHES = {"upper": (slice(60, 160), slice(300, 400)), "lower": (slice(560, 660), slice(600, 700))}
# Percentiles of the score summary (real references are quoted as medians, p10-p90 or p5-p95).
QUANTILES = (5, 10, 25, 50, 75, 90, 95)
SUMMARY_ROWS = (("card brightness (luma)", "card_brightness"), ("upper sheet luma", "upper_luma"),
                ("upper sheet green share", "upper_green_share"), ("lower sheet luma", "lower_luma"),
                ("lower sheet green share", "lower_green_share"), ("noise upper sheet", "noise_upper_sheet"),
                ("noise lower sheet", "noise_lower_sheet"), ("exposure gain", "exposure_gain"))


def quantiles(values) -> dict:
    """n and the QUANTILES percentiles of the values that are not None."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    out: dict = {"n": int(v.size)}
    if v.size:
        out.update({f"p{q}": round(float(np.percentile(v, q)), 3) for q in QUANTILES})
    return out


def rule_of(problem: str) -> str:
    """The rule a judge_hard problem names: 'upper_area: brightness 54.6' -> 'upper_area: brightness'."""
    area, _, what = problem.partition(": ")
    return f"{area}: {'bare table' if what.startswith('bare') else what.rsplit(' ', 1)[0]}"


def score_summary(rows: list[dict]) -> dict:
    """Set-level summary of the score rows, in the units of the real references: the pass
    fraction of the condition check (and without its bare-table rule, which parts in
    view trip), percentiles of the check's measures, of the sheet noise (only patches
    the instance map shows bare) and of the exposure gain, and per class the box measure
    (part top over bare upper sheet, linear) and the sRGB class luma over the upper sheet."""
    n = len(rows)
    passed = sum(bool(r["pass"]) for r in rows)
    bare_only = sum(all(rule_of(p).endswith("bare table") for p in r["problems"]) for r in rows)
    classes: dict[str, list[float]] = {}
    boxes: dict[str, list[float]] = {}
    for r in rows:
        for k, vs in (r.get("class_luma") or {}).items():
            classes.setdefault(k, []).extend(v / r["upper"][1] for v in vs if r["upper"][1] > 0)
        for c, ratio in r.get("box_over_upper_sheet") or []:
            boxes.setdefault(c, []).append(ratio)

    def clean(r: dict, side: str) -> bool:
        return (r.get("noise_clean") or {}).get(side, True)

    return {
        "frames": n, "pass": passed, "pass_fraction": round(passed / n, 3) if n else None,
        "pass_without_bare_rule": bare_only,
        "pass_without_bare_rule_fraction": round(bare_only / n, 3) if n else None,
        "fails_by_rule": dict(sorted(Counter(rule_of(p) for r in rows for p in r["problems"]).items())),
        "card_brightness": quantiles(r["card_brightness"] for r in rows),
        "upper_luma": quantiles(r["upper"][1] for r in rows),
        "upper_green_share": quantiles(r["upper"][0] for r in rows),
        "lower_luma": quantiles(r["lower"][1] for r in rows),
        "lower_green_share": quantiles(r["lower"][0] for r in rows),
        "noise_upper_sheet": quantiles(r["noise_upper_sheet"] for r in rows if clean(r, "upper")),
        "noise_lower_sheet": quantiles(r["noise_lower_sheet"] for r in rows if clean(r, "lower")),
        "exposure_gain": quantiles(r.get("exposure_gain") for r in rows),
        "class_over_upper_sheet": {k: round(float(np.median(v)), 2) for k, v in sorted(classes.items()) if v},
        "box_over_upper_sheet": {k: {"median": round(float(np.median(v)), 2), "n": len(v),
                                     "range": [round(min(v), 2), round(max(v), 2)], **quantiles(v)}
                                 for k, v in sorted(boxes.items())},
    }


def format_summary(summary: dict, source: str) -> str:
    """The summary as a small text table, one line per measure, percentiles across."""
    def line(label: str, q: dict) -> str:
        cells = "".join(f"{q[f'p{p}']:>8.3g}" if f"p{p}" in q else f"{'-':>8}" for p in QUANTILES)
        return f"{label:<28}{q['n']:>6}{cells}"

    n = summary["frames"]
    header = f"{'measure':<28}{'n':>6}" + "".join(f"{f'p{p}':>8}" for p in QUANTILES)
    lines = [f"Rendered set: {source} ({n} frames)",
             f"Condition check: {summary['pass']}/{n} pass ({summary['pass_fraction']}); "
             f"{summary['pass_without_bare_rule']}/{n} without the bare-table rule "
             f"({summary['pass_without_bare_rule_fraction']})"]
    if summary["fails_by_rule"]:
        lines.append("Fails by rule: " + "; ".join(f"{k} {v}" for k, v in summary["fails_by_rule"].items()))
    lines += ["", header] + [line(label, summary[key]) for label, key in SUMMARY_ROWS]
    lines += ["", "Box measure, part top over bare upper sheet (linear luminance)", header]
    lines += [line(cls, q) for cls, q in summary["box_over_upper_sheet"].items()] or ["(none: give --scenes)"]
    return "\n".join(lines) + "\n"


def cmd_score(args) -> int:
    """Condition check, noise, class brightness and the box measure of every rendered
    frame of a dir (the box measure needs the specs, --scenes), then the set's summary.

    Works on what production renders write (frame_*_rgb.png, _inst.png, _meta.json and
    the scene specs), no linear arrays: the box measure linearises the 8-bit frame, as
    the real frames are measured. --run data/synth/<arm> scores its render/ with its
    specs/ and writes score.json and score.txt beside them."""
    import cv2
    import yaml

    if args.run:
        run = Path(args.run)
        renders = Path(args.renders) if args.renders else run / "render"
        scenes = args.scenes or str(run / "specs")
        out = args.out or str(run / "score.json")
        summary_path = args.summary or str(run / "score.txt")
    elif args.renders:
        renders, scenes, out, summary_path = Path(args.renders), args.scenes, args.out, args.summary
    else:
        raise SystemExit("score: give --run <set folder> or --renders <render dir>")
    crit = yaml.safe_load(open(args.criteria, encoding="utf-8"))
    sizes = yaml.safe_load(open(PROJECT_ROOT / "config/synthgen.yaml", encoding="utf-8"))["objects"]["mesh_sizes_mm"]
    rows = []
    for p in sorted(renders.glob("frame_*_rgb.png")):
        bgr = cv2.imread(str(p))
        if bgr is None:
            raise SystemExit(f"score: unreadable frame {p}")
        rgb = bgr[..., ::-1].copy()
        m = condition_measure(rgb, crit)
        problems = judge_hard(m, crit)
        lum = luma601(rgb.astype(np.float32)).astype(np.float32)
        row = {"frame": p.name, "pass": not problems, "problems": problems,
               "card_brightness": round(m["card_brightness"], 1),
               "upper": [round(m["upper_area"]["green_share"], 3), round(m["upper_area"]["brightness"], 1)],
               "lower": [round(m["lower_area"]["green_share"], 3), round(m["lower_area"]["brightness"], 1)],
               "noise_lower_sheet": round(highpass_noise_std(lum[NOISE_PATCHES["lower"]]), 2),
               "noise_upper_sheet": round(highpass_noise_std(lum[NOISE_PATCHES["upper"]]), 2)}
        inst_path = p.with_name(p.name.replace("_rgb.png", "_inst.png"))
        meta_path = p.with_name(p.name.replace("_rgb.png", "_meta.json"))
        if inst_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            inst = cv2.imread(str(inst_path), cv2.IMREAD_UNCHANGED)
            # A noise patch counts only when one surface fills it: a part or a
            # distractor in it adds edges that are not sensor noise.
            row["noise_clean"] = {side: bool(np.unique(inst[sl]).size == 1)
                                  for side, sl in NOISE_PATCHES.items()}
            cb = class_brightness(rgb, inst, meta)
            row["class_luma"] = {k: [round(v, 1) for v in vs] for k, vs in cb.items()}
            if scenes:
                spec = json.loads((Path(scenes) / meta["scene"]).read_text(encoding="utf-8"))
                row["exposure_gain"] = meta.get("exposure_gain")
                row["box_over_upper_sheet"] = [[c, round(r, 2)] for c, r in
                                               top_box_ratios(rgb, inst, meta, spec, sizes)]
        rows.append(row)
        if not args.quiet:
            print(json.dumps(row))
    summary = score_summary(rows)
    text = format_summary(summary, str(renders))
    print(text, end="")
    if out:
        Path(out).write_text(json.dumps({"rows": rows, "summary": summary}, indent=1), encoding="utf-8")
    if summary_path:
        Path(summary_path).write_text(text, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--results", required=True,
                   help="sessions folder of the data record (<record>/DTwinGP7-data/cell/sessions)")
    m.add_argument("--criteria", required=True,
                   help="condition check criteria (config/condition_check.yaml)")
    m.add_argument("--out", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--measure", required=True)
    f.add_argument("--reference", required=True, help="render dir of the reference render")
    f.add_argument("--criteria", required=True)
    f.add_argument("--out", required=True)
    nz = sub.add_parser("noise")
    nz.add_argument("--measure", required=True)
    nz.add_argument("--fitted", required=True, help="output of the fit step")
    nz.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("--run", default=None,
                   help="rendered set folder (data/synth/<arm>): scores its render/ with its specs/ and "
                        "writes score.json and score.txt there unless --out/--summary say otherwise")
    s.add_argument("--renders", default=None, help="render dir (instead of --run)")
    s.add_argument("--criteria", required=True,
                   help="condition check criteria (config/condition_check.yaml)")
    s.add_argument("--scenes", default=None, help="spec dir of the renders, for the box measure")
    s.add_argument("--out", default=None, help="JSON of every frame's row and the summary")
    s.add_argument("--summary", default=None, help="text summary")
    s.add_argument("--quiet", action="store_true", help="no JSON line per frame on stdout")
    args = ap.parse_args(argv)
    return {"measure": cmd_measure, "reference": cmd_reference, "fit": cmd_fit, "noise": cmd_noise,
            "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
