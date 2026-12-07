#!/usr/bin/env python
"""
gen_product_meshes.py

Generate box meshes for the objects in the paper dataset, from caliper measurements.

Measurement source
------------------
Measured with calipers on 2026-09-11 (length × width × height, mm):

    carton (2 sizes)  180×120×120  and  180×100× 80
    plastic_box       180×140× 30
    wood_box          190×190×150
    metal_box         190×135× 85
    inox_box          180× 85× 40

The carton class covers two real boxes of different sizes, so it has two meshes,
carton_large and carton_small, with the same class label carton (see config/synthgen.yaml,
objects section).

Rounded corners of the metal box
--------------------------------
metal_box is a tin box with four rounded vertical corners (seen from above). The 28.8 mm
radius was measured on the YOLO-seg labels of the training set (2026-11-06), using every
std/metal_box image in _work/splits/train.txt with exactly one metal_box polygon lying fully
inside the frame (68 images). Each polygon is fitted with a rounded rectangle in the image
plane (center, angle, length l, width w, radius rho, in px; distance from the label vertices
to the outline, soft-L1), then r = rho x 135 / w and rho x 190 / l, averaging the two.
This needs no camera height for the August capture sessions (before the September 18
calibration). Keeping the 45 images whose l / w is within 4% of 190 / 135 gives a median of
28.8 mm, a 95% bootstrap interval of 27.1-29.5 and a median vertex residual of 0.62 px.
Flat lid: the depth images of the E2 hard pick run put the top face at 83.1 mm in the middle
and 83.7-84.5 mm near the edges, with no measurable bulge or rounded edge, so the top and
bottom faces are flat and the top edges square.

Each rounded corner has 16 segments (5.6 deg; the facets deviate from the arc by 0.04 mm).
The renderer smooth-shades the vertical faces whose normals are off the mesh X and Y axes
(the corner bands) and flat-shades every other face (render_blenderproc.import_mesh), so
the top face stays flat.

Why the sizes come from calipers
--------------------------------
Horizontal sizes measured from the RGB-D images depend on the focal length. A focal length
derived from a 69° FOV is wrong here: that is the color FOV of the D435, not of the D455.
It shrinks every horizontal edge by a factor of about 1.4 (e.g., metal 139×99 instead of
190×135). Heights come from depth alone and agree with the calipers within 1 to 5 mm,
which serves as a cross-check of the depth data. The two carton height peaks at 82 and
125 mm in the depth data are two boxes of different sizes, not one box resting on two
different faces.

Why the geometry must be right
------------------------------
The plane depth mode (postprocess.z_from_ground_plane) puts the object's top face at
Z_table + h, with h taken from the mesh; any error in h becomes the same vertical error in
the grasp point. The jaws open from 180 mm (fully closed) to 216 mm (fully open), so each
object can only be gripped across its 180 to 190 mm edge, and the clearance on each side
while lowering is only 13 to 18 mm.

Usage:
    python scripts/gen_product_meshes.py            # writes models/objects/*.stl
    python scripts/gen_product_meshes.py --dry-run
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "models" / "objects"

# name -> (X long side, Y short side, Z height) mm. Axes: centered in X/Y, base at Z = 0.
PRODUCTS: dict[str, tuple[float, float, float]] = {
    "carton_large": (180.0, 120.0, 120.0),
    "carton_small": (180.0, 100.0,  80.0),
    "plastic_box":  (180.0, 140.0,  30.0),
    "wood_box":     (190.0, 190.0, 150.0),
    "metal_box":    (190.0, 135.0,  85.0),
    "inox_box":     (180.0,  85.0,  40.0),
}

# Vertical corner radius (mm, seen from above); objects not listed here have square corners.
CORNER_RADIUS_MM: dict[str, float] = {
    "metal_box": 28.8,      # measured on the train labels, see top of file
}
CORNER_SEGMENTS = 16        # segments per 90 deg rounded corner

# Meshes that fit no object and are deleted: carton.stl (one size, wrong horizontal sizes).
STALE = ("carton",)


def box_triangles(sx: float, sy: float, sz: float):
    """The 12 triangles of a box: centered in X/Y, base at z=0. Normals point outward."""
    x, y = sx / 2.0, sy / 2.0
    v = [(-x, -y, 0.0), (x, -y, 0.0), (x, y, 0.0), (-x, y, 0.0),
         (-x, -y, sz), (x, -y, sz), (x, y, sz), (-x, y, sz)]
    quads = [((0, 3, 2, 1), (0, 0, -1)),      # bottom
             ((4, 5, 6, 7), (0, 0, 1)),       # top
             ((0, 1, 5, 4), (0, -1, 0)),
             ((1, 2, 6, 5), (1, 0, 0)),
             ((2, 3, 7, 6), (0, 1, 0)),
             ((3, 0, 4, 7), (-1, 0, 0))]
    for (a, b, c, d), n in quads:
        yield n, (v[a], v[b], v[c])
        yield n, (v[a], v[c], v[d])


def rounded_outline(sx: float, sy: float, r: float, n_arc: int = CORNER_SEGMENTS):
    """Top-view outline of an sx x sy rectangle with its four corners rounded to radius r,
    counterclockwise, n_arc segments per corner (n_arc + 1 points, including the two ends
    that join the straight edges)."""
    import math
    if not 0.0 < r < min(sx, sy) / 2.0:
        raise ValueError(f"corner radius {r} must be in (0, {min(sx, sy) / 2.0})")
    x, y = sx / 2.0 - r, sy / 2.0 - r
    pts = []
    for cx, cy, a0 in ((x, y, 0.0), (-x, y, 90.0), (-x, -y, 180.0), (x, -y, 270.0)):
        for k in range(n_arc + 1):
            a = math.radians(a0 + 90.0 * k / n_arc)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def rounded_box_triangles(sx: float, sy: float, sz: float, r: float):
    """Triangles of a box with four vertical corners rounded to radius r: centered in X/Y,
    base at z = 0, normals pointing outward. The top and bottom faces are triangle fans around
    the center; each outline segment gives one vertical face (two triangles)."""
    import math
    ring = rounded_outline(sx, sy, r)
    n = len(ring)
    top_c, bot_c = (0.0, 0.0, sz), (0.0, 0.0, 0.0)
    for i in range(n):
        (ax, ay), (bx, by) = ring[i], ring[(i + 1) % n]
        yield (0.0, 0.0, 1.0), (top_c, (ax, ay, sz), (bx, by, sz))
        yield (0.0, 0.0, -1.0), (bot_c, (bx, by, 0.0), (ax, ay, 0.0))
        ex, ey = bx - ax, by - ay
        ln = math.hypot(ex, ey)
        nrm = (ey / ln, -ex / ln, 0.0)            # outward: the outline is counterclockwise
        a0, b0, b1, a1 = (ax, ay, 0.0), (bx, by, 0.0), (bx, by, sz), (ax, ay, sz)
        yield nrm, (a0, b0, b1)
        yield nrm, (a0, b1, a1)


def write_stl(path: Path, sx: float, sy: float, sz: float, r: float = 0.0) -> int:
    tris = list(rounded_box_triangles(sx, sy, sz, r) if r > 0.0 else box_triangles(sx, sy, sz))
    buf = bytearray(b"\x00" * 80)                 # empty (all-zero) 80-byte header
    buf += struct.pack("<I", len(tris))
    for n, (p, q, r) in tris:
        buf += struct.pack("<3f", *n)
        for pt in (p, q, r):
            buf += struct.pack("<3f", *pt)
        buf += struct.pack("<H", 0)
    path.write_bytes(bytes(buf))
    return len(buf)


def main(dry: bool) -> None:
    print("%-14s %-22s %-24s %s" % ("class", "old mesh", "new mesh", "status"))
    for name, (sx, sy, sz) in PRODUCTS.items():
        p = OUT_DIR / f"{name}.stl"
        old = "(none)"
        if p.exists():
            b = p.read_bytes()
            nt = struct.unpack("<I", b[80:84])[0]
            import numpy as np
            vv = np.concatenate([np.frombuffer(b[84 + i * 50 + 12:84 + i * 50 + 48],
                                               "<f4").reshape(3, 3) for i in range(nt)])
            e = vv.max(0) - vv.min(0)
            old = "%.0fx%.0fx%.0f" % (e[0], e[1], e[2])
        r = CORNER_RADIUS_MM.get(name, 0.0)
        new = "%.0fx%.0fx%.0f" % (sx, sy, sz) + (" corner r %.1f" % r if r else "")
        if dry:
            print("%-14s %-22s %-24s %s" % (name, old, new, "(dry-run)"))
            continue
        n = write_stl(p, sx, sy, sz, r)
        print("%-14s %-22s %-24s wrote %d bytes" % (name, old, new, n))
    for name in STALE:
        p = OUT_DIR / f"{name}.stl"
        if p.exists():
            if dry:
                print("%-14s would be deleted (replaced by carton_large and carton_small)" % name)
            else:
                p.unlink()
                print("%-14s deleted (replaced by carton_large and carton_small)" % name)
    if dry:
        print("\n(dry-run: nothing written)")
    else:
        print("\n-> %s" % OUT_DIR)
        print("Keep in sync: config/synthgen.yaml (classes + class_ids),")
        print("              src/synthgen/auto_label.py DEFAULT_CLASS_NAMES,")
        print("              src/utils/dataset_check.py EXPECTED_NAMES.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args().dry_run)
