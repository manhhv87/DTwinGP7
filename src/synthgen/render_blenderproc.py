# `blenderproc run` REFUSES a script whose first line that is neither blank nor a
# comment is anything other than the blenderproc import: it strips comments and blank
# lines and checks the very first survivor (SetupUtility.check_if_setup_utilities_are_
# at_the_top). A module docstring counts as that first line and fails the check, so the
# import leads the file, the description is assigned to __doc__ below, and there is no
# `from __future__ import annotations` (it may only follow a docstring, never an import).
# Blender 4.2 ships Python 3.11, where the builtin generics below need no future import.
import blenderproc as bproc

__doc__ = """
BlenderProc2 rendering backend for the anchored/blind synthetic generator.

This file does NOT run in the repo venv. BlenderProc bundles its own Blender
Python; run it from the repo root as:

    blenderproc run src/synthgen/render_blenderproc.py -- \
        --scenes data/synth/<run>/specs --out data/synth/<run>/render

(`pip install blenderproc` in any Python >= 3.10 env provides the `blenderproc`
launcher; first run downloads Blender automatically.)

Input:  scene_*.json specs written by scene_sampler.SceneSampler (mm units,
        OpenCV camera convention: +Z looks forward/down), and the render, sensor and
        hard_profile sections of config/synthgen.yaml (--config).
Output per frame (contract consumed by auto_label.convert_render_output):
    frame_<idx>_rgb.png     rendered RGB, 8-bit sRGB after the sensor model
    frame_<idx>_inst.png    instance map (uint16 PNG; 0 = background)
    frame_<idx>_meta.json   {"instances": {inst_id: class_id}, "scene": <spec file>}
and once per output directory render_manifest.json: samples, device, Blender and
BlenderProc versions, the profile and its hash, the digests of the specs' generator
profile and of the generator code, and the commit (hard_profile.build_manifest).

Design notes:
  - mm to m conversion happens HERE (Blender works in meters).
  - OpenCV cam to Blender cam: right-multiply by diag(1,-1,-1) (flip Y,Z axes).
  - Every colour in the config and the specs is sRGB-encoded (a measured camera
    value / 255); Base Color is scene-linear, so each one is linearised first
    (sensor_model.srgb_to_linear).
  - The scene is the hard condition of the trials (hard_profile.py): green sheet in
    two parts split by the black strip, the 21 cards, the cell around the table's
    edges. The spec's background albedo is the upper sheet's colour.
  - Light: the spec's area luminaires (600 mm panels above the cell) and its overhead
    (the world), as the sampler drew them (hard_profile.luminaire_lights): the spec's
    uniform radiance (environment.radiance_rgb) shaped over directions by the profile's
    overhead section (hard_profile.overhead_shape: brighter towards +x, as the mirror
    top of the inox box shows it on the E2 trial frames), the same for every spec.
  - Reflectances: a dielectric's Base Color is its albedo in the units of the config
    (the bare standard table is 0.305 linear), about 0.46 of physical. Every PHYSICAL
    specular reflectance is multiplied by render.reflectance_scale to match: an
    anchored metal's f0_rgb, the dielectric specular (Specular IOR Level 0.5, F0 0.04)
    and a clear coat's weight. The wide-range recipe draws no f0_rgb: its albedo_rgb
    (sRGB-encoded, uniform per channel) is the Base Color of every part, linearised
    and NOT scaled, also when the part is drawn metallic, so a wide-range metal's F0
    spans 0 to 0.89 linear; that span holds the anchored metals' scaled F0 (0.11 to
    0.26 linear), the only claim the wide range has to meet.
  - Top-face textures (anchored specs, material "top_texture"; top_texture.py): the
    top face of the mesh (its polygons facing +z at the top of the bounding box) takes
    a second material whose Base Color is the material's linear colour times the
    texture's mean-one pattern, mapped over the face in the mesh's own axes (u along
    mesh x, v along mesh y); the other faces keep the flat colour. The pattern is
    decoded by top_texture.decode and handed to Blender as a float image, so Blender's
    colour management never touches it. Each file is checked against the spec's
    SHA-256 once per run.
  - Cycles renders scene-linear EXR; sensor_model.apply_sensor then applies white
    balance, the gain (sensor.gain times the scene's exposure gain), Poisson-Gaussian
    noise and the sRGB curve (Blender's "Standard" view, no tone mapping) in numpy.
    A spec without an exposure draw (spec_version < 3) is refused.
  - Faces are shaded flat, except the vertical faces whose normal lies off the mesh's
    X and Y axes: the bands of the rounded corners of metal_box, shaded smooth
    (import_mesh). A product material with a face_pattern (the anchored metal box)
    multiplies its top face's reflectance by that pattern (apply_face_pattern).
  - Meshes are placed so their bounding-box bottom rests at the spec height
    xyz_mm[2]: the table top, or the top of the part underneath for a stack (STL
    origins are arbitrary).
  - Rerunning the same command continues an interrupted batch: a frame whose files
    are complete (hard_profile.frame_complete: listed in the manifest, PNGs written
    to the end, meta naming the spec and its SHA-256) is skipped, every other frame
    is rendered. Files are written under a temporary name and renamed, so a kill
    leaves no half-written frame under the final name. A frame that fails stops the
    batch with a message naming it, exit code 4; its partial files are removed and
    the manifest lists only complete frames, so the rerun starts at that frame.
  - SMOKE TEST before a full run:
        blenderproc run src/synthgen/render_blenderproc.py -- \
            --scenes <dir-with-3-specs> --out /tmp/smoke --samples 16
"""

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

MM = 1e-3  # mm to m
# Per-frame noise stream: drawn from (spec seed, scene index, this tag), so the
# sensor noise of a frame is reproducible yet independent of the sampler's draws.
NOISE_STREAM_TAG = 0x5E45
# Specular IOR Level of a dielectric: 0.5 leaves the F0 of its IOR (1.5: 0.04),
# before render.reflectance_scale.
DIELECTRIC_SPECULAR_LEVEL = 0.5


def _cv_to_blender_cam(T_cv_m: np.ndarray) -> np.ndarray:
    """OpenCV camera pose (+Z forward, +Y down) to Blender (-Z forward, +Y up)."""
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    return T_cv_m @ flip


def _pose_from_spec(xyz_mm: list[float], yaw_deg: float) -> np.ndarray:
    """(x, y, z) mm + yaw to a 4x4 pose in meters (rotation about Z only)."""
    yaw = np.deg2rad(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T[:3, 3] = np.asarray(xyz_mm, dtype=float) * MM
    return T


def main() -> int:
    # bpy exists only inside Blender; blenderproc itself is imported at the top of the
    # file, because the launcher refuses a script that does not open with that import.
    try:
        import bpy
    except ImportError:
        print(
            "bpy not available: this script only runs under Blender. Run via:\n"
            "  blenderproc run src/synthgen/render_blenderproc.py -- --scenes ... --out ...",
            file=sys.stderr,
        )
        return 2
    from PIL import Image  # bundled with the blenderproc environment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", required=True, help="Dir with scene_*.json specs")
    parser.add_argument("--out", required=True, help="Output dir for rendered frames")
    parser.add_argument("--config", default="config/synthgen.yaml",
                        help="Config with the render, sensor and hard_profile sections "
                             "(relative paths are taken from the repo root)")
    parser.add_argument("--samples", type=int, default=0,
                        help="Cycles samples/px; 0 = render.samples of the config. "
                             "Lower only for a smoke test: the value is written to the "
                             "manifest, and packaging refuses arms that differ in it")
    parser.add_argument("--limit", type=int, default=0,
                        help="Render only the first N specs (0 = all)")
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                        help="Render device. 'gpu' REQUIRES a usable GPU and stops if "
                             "there is none, so a batch meant for the GPU machine "
                             "cannot quietly spend hours on its CPU instead. "
                             "'auto' leaves the choice to BlenderProc.")
    parser.add_argument("--save-linear", action="store_true",
                        help="Also write frame_<idx>_linear.npy, the scene-linear render "
                             "before the sensor model (scripts/fit_hard_profile.py)")
    args = parser.parse_args()

    scenes_dir = Path(args.scenes)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent.parent
    # The two helpers are plain modules next to this file. Imported as top-level
    # modules, because src.synthgen's __init__ pulls in pydantic, which Blender's
    # Python does not have.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import hard_profile as hp
    import sensor_model as sm
    import top_texture as tt

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path
    cfg = hp.load_render_config(config_path)
    sm.check_sensor(cfg["sensor"])
    rcfg = cfg["render"]
    samples = int(args.samples) if args.samples > 0 else int(rcfg["samples"])

    spec_files = sorted(scenes_dir.glob("scene_*.json"))
    if args.limit > 0:
        spec_files = spec_files[: args.limit]
    if not spec_files:
        print(f"No scene_*.json in {scenes_dir}", file=sys.stderr)
        return 1
    # (spec path, spec, frame stem, SHA-256 of the spec's bytes); the hash goes into
    # the frame's meta, so a rerun can tell a frame of this spec from one of another.
    batch = []
    for spec_path in spec_files:
        raw = spec_path.read_bytes()
        spec = json.loads(raw)
        batch.append((spec_path, spec, f"frame_{int(spec['index']):06d}",
                      hashlib.sha256(raw).hexdigest()))

    # Frames already in the directory must come from a batch rendered the same way,
    # which only a manifest can show. Frames without one come from a renderer that
    # wrote none (the Filmic, uniform-plane renders) and must not be mixed with these.
    manifest_path = out_dir / hp.MANIFEST_NAME
    old_manifest = None
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            old_manifest = json.load(f)
    elif any(out_dir.glob("frame_*_rgb.png")):
        print(f"{out_dir} holds frames but no {hp.MANIFEST_NAME}: they were rendered "
              "before the hard profile. Use a new output directory.", file=sys.stderr)
        return 1

    bproc.init()
    if args.device == "cpu":
        bproc.renderer.set_render_devices(use_only_cpu=True)
    elif args.device == "gpu":
        bproc.renderer.set_render_devices(desired_gpu_device_type=["OPTIX", "CUDA", "HIP"])
        # BlenderProc falls back to the CPU when it finds no usable GPU, and says so
        # only in passing. On a 3000-image batch that fallback costs hours, so check.
        if bpy.context.scene.cycles.device != "GPU":
            print("--device gpu was asked for, but Cycles ended up on the CPU: no "
                  "usable OPTIX/CUDA/HIP device. Check the driver, or run with "
                  "--device cpu deliberately.", file=sys.stderr)
            return 3
    # The manifest names every device used, not only the backend: a GPU batch also
    # renders on the CPU (BlenderProc enables both), and arms compared in one
    # experiment must come from one machine type (hard_profile.render_device).
    cycles_prefs = bpy.context.preferences.addons["cycles"].preferences
    kind = str(bpy.context.scene.cycles.device)
    compute = str(cycles_prefs.compute_device_type)
    if kind == "GPU":
        used = [d.name for d in cycles_prefs.get_devices_for_type(compute) if d.use]
    else:
        used = [d.name for d in cycles_prefs.get_devices_for_type("CPU")]
    device = hp.render_device(kind, compute, used)
    print(f"Render device: {device} (--device {args.device})")

    # Render settings come from the config so that every batch of every arm uses the
    # same ones, and they are written to the manifest. BlenderProc's defaults
    # (glossy_bounces 0, max_bounces 3) leave a mirror nothing to reflect, so the inox
    # box, the class the hard condition is about, renders black.
    bproc.renderer.set_max_amount_of_samples(samples)
    bproc.renderer.set_noise_threshold(float(rcfg["noise_threshold"]))
    bproc.renderer.set_denoiser(rcfg["denoiser"])
    bproc.renderer.set_light_bounces(
        diffuse_bounces=int(rcfg["diffuse_bounces"]),
        glossy_bounces=int(rcfg["glossy_bounces"]),
        max_bounces=int(rcfg["max_bounces"]),
        transmission_bounces=int(rcfg["transmission_bounces"]),
        transparent_max_bounces=int(rcfg["transparent_max_bounces"]))
    # Scene-linear float output; the sensor model does the camera's encoding. The
    # view transform is set to Standard as well so that no tone curve hides anywhere.
    bproc.renderer.set_output_format(file_format="OPEN_EXR", color_depth=32,
                                     view_transform=rcfg["view_transform"])
    # Physical specular reflectances in the albedo units of the config (see __doc__).
    reflectance_scale = float(rcfg["reflectance_scale"])
    render_settings = {
        "samples": samples,
        "denoiser": rcfg["denoiser"],
        "noise_threshold": float(rcfg["noise_threshold"]),
        "diffuse_bounces": int(rcfg["diffuse_bounces"]),
        "glossy_bounces": int(rcfg["glossy_bounces"]),
        "max_bounces": int(rcfg["max_bounces"]),
        "transmission_bounces": int(rcfg["transmission_bounces"]),
        "transparent_max_bounces": int(rcfg["transparent_max_bounces"]),
        "view_transform": rcfg["view_transform"],
        "reflectance_scale": reflectance_scale,
        "output": "OPEN_EXR 32-bit scene-linear, then sensor_model.apply_sensor",
    }
    blender_version = str(bpy.app.version_string)
    bproc_version = str(getattr(bproc, "__version__", "unknown"))
    # What the scenes were drawn from and the code that drew and renders them, so that
    # arms compared in one experiment can be shown to come from one frozen generator.
    spec_manifest_path = scenes_dir / "manifest.json"
    spec_manifest = (json.loads(spec_manifest_path.read_text(encoding="utf-8"))
                     if spec_manifest_path.is_file() else None)
    generator = hp.generator_sha256(spec_manifest)
    code = hp.code_sha256(Path(__file__).resolve().parent)
    commit = hp.code_commit(repo_root)
    print(f"Generator profile {str(generator)[:12]}, code {code[:12]}, commit {commit}")

    # Frames of an earlier run of this directory: those of other specs are kept as
    # listed; those of this batch count only when complete, the rest are rendered.
    listed = set((old_manifest or {}).get("frames", []))
    batch_stems = {stem for _, _, stem, _ in batch}
    done = [stem for spec_path, _, stem, sha in batch
            if hp.frame_complete(out_dir, stem, spec_path.name, sha, listed)]
    kept = sorted(listed - batch_stems)

    def write_manifest(frames: list[str]) -> None:
        new = hp.build_manifest(cfg, render_settings, device=device,
                                blender_version=blender_version,
                                blenderproc_version=bproc_version,
                                config_path=str(config_path), scenes_dir=str(scenes_dir),
                                frames=kept + frames, generator=generator, code=code,
                                commit=commit)
        if old_manifest:
            hp.merge_manifest(old_manifest, new)   # refuses a batch rendered differently
        tmp = manifest_path.with_name(manifest_path.name + ".part")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(new, f, indent=2)
        os.replace(tmp, manifest_path)

    # Refuse a mismatching batch before spending hours on it, not after.
    write_manifest(done)
    if done:
        print(f"Resume: {len(set(done))} of {len(batch)} frames already complete in "
              f"{out_dir}; rendering the other {len(batch) - len(done)}")

    def import_mesh(path: Path):
        """Load STL/OBJ/PLY as a bproc MeshObject (STL via bpy operator fallback)."""
        suffix = path.suffix.lower()
        if suffix in (".obj", ".ply"):
            return bproc.loader.load_obj(str(path))[0]
        before = set(bpy.data.objects)
        try:
            bpy.ops.wm.stl_import(filepath=str(path))          # Blender >= 4.0
        except AttributeError:
            bpy.ops.import_mesh.stl(filepath=str(path))        # Blender 3.x
        new = [o for o in bpy.data.objects if o not in before]
        if not new:
            raise RuntimeError(f"STL import produced no object: {path}")
        # Blender 4.2's STL importer shades every face smooth. A box of 12 triangles
        # shares 8 vertices, so the interpolated normals bend each face like a pillow:
        # the mirror top of the inox box becomes a convex mirror that shrinks a
        # 600 mm luminaire to a dot. Every planar face is therefore shaded flat; only
        # the facets of a rounded vertical corner (normal horizontal and off the mesh's
        # X and Y axes) are smooth, so the corner renders round while the faces next to
        # it, the top among them, stay planar.
        for poly in new[0].data.polygons:
            poly.use_smooth = smooth_facet(poly.normal)
        return bproc.python.types.MeshObjectUtility.MeshObject(new[0])

    def smooth_facet(n) -> bool:
        """A facet of a rounded vertical corner: horizontal normal, off the X and Y axes."""
        return abs(n[2]) < 1e-4 and min(abs(n[0]), abs(n[1])) > 1e-4

    def apply_face_pattern(mat, pattern: dict, size_mm) -> None:
        """Scale the top face's reflectance (object-space normal z > 0.5) by the pattern
        p(a, b) = floor + (1 - floor) exp(-(a/sa)^2 - (b/sb)^2), peak 1, with a, b the
        object coordinates (the STL is in mm, centred in X and Y): the Base Color (the
        metal's F0) by p / mean, mean the pattern's mean over the L x W rectangle of the
        top face, so f0_rgb stays the face's mean reflectance; the clear coat's weight by p,
        so it keeps the fitted weight at the bright middle and fades with the base towards
        the rim. Other faces keep the plain material."""
        import math
        floor = float(pattern["floor"])
        sa, sb = (float(v) for v in pattern["sigma_mm"])
        L, W = float(size_mm[0]), float(size_mm[1])
        mean = floor + (1.0 - floor) * (sa * math.sqrt(math.pi) * math.erf(L / (2.0 * sa)) / L) \
            * (sb * math.sqrt(math.pi) * math.erf(W / (2.0 * sb)) / W)
        nt = mat.blender_obj.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        base = list(bsdf.inputs["Base Color"].default_value)[:3]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        scale = nt.nodes.new("ShaderNodeVectorMath"); scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = (1.0 / sa, 1.0 / sb, 0.0)
        nt.links.new(tc.outputs["Object"], scale.inputs[0])
        dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
        nt.links.new(scale.outputs["Vector"], dot.inputs[0])
        nt.links.new(scale.outputs["Vector"], dot.inputs[1])
        neg = nt.nodes.new("ShaderNodeMath"); neg.operation = "MULTIPLY"
        neg.inputs[1].default_value = -1.0
        nt.links.new(dot.outputs["Value"], neg.inputs[0])
        ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"
        nt.links.new(neg.outputs["Value"], ex.inputs[0])
        pat = nt.nodes.new("ShaderNodeMath"); pat.operation = "MULTIPLY_ADD"   # e (1 - f) + f
        pat.inputs[1].default_value = 1.0 - floor
        pat.inputs[2].default_value = floor
        nt.links.new(ex.outputs["Value"], pat.inputs[0])
        # top = normal z > 0.5; factor = 1 + top (pattern / mean - 1)
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Normal"], sep.inputs[0])
        top = nt.nodes.new("ShaderNodeMath"); top.operation = "GREATER_THAN"
        top.inputs[1].default_value = 0.5
        nt.links.new(sep.outputs["Z"], top.inputs[0])
        rel = nt.nodes.new("ShaderNodeMath"); rel.operation = "MULTIPLY_ADD"   # p / mean - 1
        rel.inputs[1].default_value = 1.0 / mean
        rel.inputs[2].default_value = -1.0
        nt.links.new(pat.outputs["Value"], rel.inputs[0])
        fac = nt.nodes.new("ShaderNodeMath"); fac.operation = "MULTIPLY_ADD"   # top rel + 1
        fac.inputs[2].default_value = 1.0
        nt.links.new(top.outputs["Value"], fac.inputs[0])
        nt.links.new(rel.outputs["Value"], fac.inputs[1])
        col = nt.nodes.new("ShaderNodeVectorMath"); col.operation = "SCALE"
        col.inputs[0].default_value = base
        nt.links.new(fac.outputs["Value"], col.inputs["Scale"])
        nt.links.new(col.outputs["Vector"], bsdf.inputs["Base Color"])
        coat = float(bsdf.inputs["Coat Weight"].default_value)
        if coat > 0.0:
            # coat weight (1 + top (p - 1)) coat
            crel = nt.nodes.new("ShaderNodeMath"); crel.operation = "SUBTRACT"
            crel.inputs[1].default_value = 1.0
            nt.links.new(pat.outputs["Value"], crel.inputs[0])
            cfac = nt.nodes.new("ShaderNodeMath"); cfac.operation = "MULTIPLY_ADD"
            cfac.inputs[2].default_value = 1.0
            nt.links.new(top.outputs["Value"], cfac.inputs[0])
            nt.links.new(crel.outputs["Value"], cfac.inputs[1])
            cw = nt.nodes.new("ShaderNodeMath"); cw.operation = "MULTIPLY"
            cw.inputs[1].default_value = coat
            nt.links.new(cfac.outputs["Value"], cw.inputs[0])
            nt.links.new(cw.outputs["Value"], bsdf.inputs["Coat Weight"])

    # The overhead's shape over directions (hard_profile.overhead_shape), the same for
    # every spec: Background strength exp(g clip(w_x)) / norm on the spec's uniform
    # radiance, w the world direction (Generated coordinates of the world).
    shape = hp.overhead_shape(cfg)

    def set_overhead(radiance_rgb) -> None:
        if shape["gradient_x"] == 0.0:
            bproc.renderer.set_world_background([float(v) for v in radiance_rgb], strength=1.0)
            return
        world = bpy.context.scene.world
        world.use_nodes = True
        nt = world.node_tree
        bg = nt.nodes.get("Background")
        if "overhead_shape" not in nt.nodes:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(tc.outputs["Generated"], sep.inputs[0])
            clamp = nt.nodes.new("ShaderNodeClamp")
            clamp.inputs["Min"].default_value, clamp.inputs["Max"].default_value = shape["clip_x"]
            nt.links.new(sep.outputs["X"], clamp.inputs["Value"])
            mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
            mul.inputs[1].default_value = shape["gradient_x"]
            nt.links.new(clamp.outputs["Result"], mul.inputs[0])
            ex = nt.nodes.new("ShaderNodeMath"); ex.operation = "EXPONENT"
            nt.links.new(mul.outputs["Value"], ex.inputs[0])
            norm = nt.nodes.new("ShaderNodeMath"); norm.operation = "MULTIPLY"
            norm.name = "overhead_shape"
            norm.inputs[1].default_value = 1.0 / shape["norm"]
            nt.links.new(ex.outputs["Value"], norm.inputs[0])
            nt.links.new(norm.outputs["Value"], bg.inputs["Strength"])
        for link in list(bg.inputs["Color"].links):
            nt.links.remove(link)
        bg.inputs["Color"].default_value = [float(v) for v in radiance_rgb] + [1.0]

    def place_on_surface(obj, z_support_m: float) -> None:
        """Shift the object so its bounding-box bottom sits at the support height."""
        bb = np.array(obj.get_bound_box())          # 8x3 world coords
        dz = z_support_m - float(bb[:, 2].min())
        loc = np.array(obj.get_location())
        obj.set_location(loc + np.array([0.0, 0.0, dz]))

    def flat_polygon(name: str, polygon_mm, z_mm: float):
        """One flat face, normal up, from a CCW polygon in mm."""
        mesh = bpy.data.meshes.new(name)
        verts = [(float(x) * MM, float(y) * MM, float(z_mm) * MM) for x, y in polygon_mm]
        mesh.from_pydata(verts, [], [list(range(len(verts)))])
        mesh.update()
        return bproc.object.create_from_blender_mesh(mesh, name)

    def matte(name: str, albedo_srgb):
        """Lambertian material: the static elements were fitted as pure diffuse
        surfaces, so their brightness is exactly albedo times irradiance."""
        mat = bproc.material.create(name)
        mat.set_principled_shader_value(
            "Base Color", [float(v) for v in sm.srgb_to_linear(albedo_srgb)] + [1.0])
        mat.set_principled_shader_value("Roughness", 1.0)
        mat.set_principled_shader_value("Specular IOR Level", 0.0)
        return mat

    textures: dict[str, object] = {}

    def texture_image(tex: dict):
        """The Blender float image of a top-face texture (decoded pattern, rows
        flipped: Blender's first row is the bottom one), made once per file."""
        if tex["sha256"] in textures:
            return textures[tex["sha256"]]
        path = repo_root / tex["file"]
        sha = tt.file_sha256(path)
        if sha != tex["sha256"]:
            raise ValueError(f"texture {tex['file']} has SHA-256 {sha[:12]}, the spec "
                             f"{tex['sha256'][:12]}")
        t = tt.decode(tt.read_png(path), float(tex["scale"]))
        h, w = t.shape[:2]
        img = bpy.data.images.new(f"toptex_{sha[:12]}", width=w, height=h, alpha=True,
                                  float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        rgba = np.concatenate([t[::-1], np.ones((h, w, 1), np.float32)], axis=2)
        img.pixels.foreach_set(rgba.astype(np.float32).ravel())
        img.update()
        img.use_fake_user = True          # kept across the per-scene clean-up
        textures[tex["sha256"]] = img
        return img

    def texture_top(mesh, side_mat, top_mat) -> None:
        """Second material slot and a UV map on the mesh's top face (polygons facing
        +z at the top of its bounding box), u along mesh x, v along mesh y."""
        me = mesh.blender_obj.data
        co = np.array([v.co[:] for v in me.vertices])
        lo, hi = co.min(axis=0), co.max(axis=0)
        mesh.replace_materials(side_mat)
        me.materials.append(top_mat.blender_obj)
        uv = me.uv_layers.new(name="top")
        n_top = 0
        for poly in me.polygons:
            if poly.normal[2] > 0.999 and abs(poly.center[2] - hi[2]) < 1e-3 * (hi[2] - lo[2]):
                poly.material_index = len(me.materials) - 1
                n_top += 1
                for li in poly.loop_indices:
                    x, y = co[me.loops[li].vertex_index][:2]
                    uv.data[li].uv = ((x - lo[0]) / (hi[0] - lo[0]), (y - lo[1]) / (hi[1] - lo[1]))
        if n_top == 0:
            raise RuntimeError(f"{mesh.get_name()}: no top face to texture")

    def product_material(name: str, ms: dict, texture=None):
        """Principled material of a workpiece: a metal's physical F0 (f0_rgb, linear)
        or a dielectric's albedo (albedo_rgb, sRGB-encoded) as Base Color, the
        dielectric specular and a clear coat, every physical reflectance times
        render.reflectance_scale. With a texture image, Base Color is the albedo
        times the image on the "top" UV map."""
        mat = bproc.material.create(name)
        if "f0_rgb" in ms:
            base = [float(v) * reflectance_scale for v in ms["f0_rgb"]]
        else:
            base = [float(v) for v in sm.srgb_to_linear(ms["albedo_rgb"])]
        mat.set_principled_shader_value("Base Color", base + [1.0])
        if texture is not None:
            nt = mat.blender_obj.node_tree
            bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            uvmap = nt.nodes.new("ShaderNodeUVMap")
            uvmap.uv_map = "top"
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = texture
            tex.interpolation = "Linear"
            tex.extension = "EXTEND"
            mult = nt.nodes.new("ShaderNodeVectorMath")
            mult.operation = "MULTIPLY"
            mult.inputs[1].default_value = base
            nt.links.new(uvmap.outputs["UV"], tex.inputs["Vector"])
            nt.links.new(tex.outputs["Color"], mult.inputs[0])
            nt.links.new(mult.outputs["Vector"], bsdf.inputs["Base Color"])
        mat.set_principled_shader_value("Roughness", float(ms["roughness"]))
        mat.set_principled_shader_value("Metallic", float(ms["metallic"]))
        mat.set_principled_shader_value("Specular IOR Level",
                                        DIELECTRIC_SPECULAR_LEVEL * reflectance_scale)
        if "coat_ior" in ms:
            mat.set_principled_shader_value("Coat Weight", reflectance_scale)
            mat.set_principled_shader_value("Coat Roughness", float(ms["coat_roughness"]))
            mat.set_principled_shader_value("Coat IOR", float(ms["coat_ior"]))
        return mat

    def write_atomic(path: Path, write) -> None:
        """Write to <name>.part, then rename: a kill leaves no half file under the name."""
        tmp = path.with_name(path.name + ".part")
        write(tmp)
        os.replace(tmp, path)

    # Compositor nodes the previous frame's enable_segmentation_output added. Each call
    # adds a file-output node and a colour node and never removes them; left in place,
    # frame k writes k identical segmentation EXRs and rendering slows down frame by
    # frame (2.1 s to 3.3 s over 20 frames).
    seg_nodes: list[str] = []
    n_nodes: int | None = None

    def render_frame(spec_path: Path, spec: dict, stem: str, spec_sha: str) -> None:
        nonlocal seg_nodes, n_nodes
        idx = int(spec["index"])
        # Only the profile fit's reference render (mode "reference") goes without a
        # session exposure and an overhead. A sampled spec without them is from
        # spec_version < 3 and is refused: it would render at a fixed exposure and
        # with no overhead.
        exposure, environment = spec.get("exposure"), spec.get("environment")
        if spec.get("mode") != "reference" and (exposure is None or environment is None):
            raise ValueError(f"{spec_path.name}: no exposure draw or environment "
                             f"(spec_version {spec.get('spec_version')}); regenerate the specs")
        exposure_gain = 1.0 if exposure is None else float(exposure["gain"])
        bproc.utility.reset_keyframes()
        # Full scene rebuild per spec keeps specs independent (slower but simple;
        # optimise later by caching meshes if render throughput becomes the bottleneck).
        for obj in bproc.object.get_all_mesh_objects():
            obj.delete()
        # Lights are NOT mesh objects, so the loop above leaves them standing. Without
        # this, every scene keeps the lights of all scenes before it. Frame 50 of a
        # batch is then lit by 50 to 100 lamps (one or two per scene), each frame
        # brighter than the last. That silently destroys the lighting factor the
        # anchored generator exists to control.
        for light_obj in [o for o in bpy.data.objects if o.type == "LIGHT"]:
            bpy.data.objects.remove(light_obj, do_unlink=True)
        # Materials and meshes are created per scene too and would otherwise pile up
        # as bg_mat.001, bg_mat.002 ... over a 3000-image run.
        for mat in [m for m in bpy.data.materials if m.users == 0]:
            bpy.data.materials.remove(mat)
        for mesh_data in [m for m in bpy.data.meshes if m.users == 0]:
            bpy.data.meshes.remove(mesh_data)

        # Static scene of the hard condition (never labelled: class id -1)
        bg = spec["background"]
        static = hp.static_elements(cfg, bg["albedo_rgb"], float(bg["z_mm"]))
        for el in static:
            plane = flat_polygon(f"{el['name']}_{idx}", el["polygon_mm"], el["z_mm"])
            plane.replace_materials(matte(f"{el['name']}_mat_{idx}", el["albedo_rgb"]))
            plane.set_cp("custom_class_id", -1)

        # Workpieces
        instances: dict[int, int] = {}
        for obj_spec in spec["objects"]:
            mesh = import_mesh(repo_root / obj_spec["mesh"])
            # The STL is modelled in mm, so the mm-to-m factor is baked into the pose
            # matrix. A separate set_scale() call is silently undone here:
            # set_local2world_mat writes the whole matrix, whose linear part carries
            # scale 1, and the mesh stays 1000x too large, large enough to swallow
            # the camera, which renders as a black frame with no object in it.
            T = _pose_from_spec(obj_spec["xyz_mm"], obj_spec["yaw_deg"])
            T[:3, :3] = T[:3, :3] * MM
            mesh.set_local2world_mat(T)
            place_on_surface(mesh, float(obj_spec["xyz_mm"][2]) * MM)
            mesh.set_cp("custom_class_id", int(obj_spec["class_id"]))
            # Without this the workpiece renders in default grey, whatever the
            # sampler drew: an STL carries no material of its own.
            ms = obj_spec.get("material")
            if ms:
                name = f"mat_{idx}_{obj_spec['class_name']}"
                side = product_material(name, ms)
                if ms.get("face_pattern"):
                    bb = np.array(mesh.blender_obj.bound_box)       # object space, mm
                    apply_face_pattern(side, ms["face_pattern"], np.ptp(bb, axis=0))
                if ms.get("top_texture"):
                    texture_top(mesh, side, product_material(
                        f"{name}_top", ms, texture_image(ms["top_texture"])))
                else:
                    mesh.replace_materials(side)

        # Distractors (never labelled: class id stays -1)
        for d in spec.get("distractors", []):
            shape = {"cube": "CUBE", "sphere": "SPHERE", "cylinder": "CYLINDER"}[d["shape"]]
            size_m = float(d["size_mm"]) * MM
            prim = bproc.object.create_primitive(shape, scale=[size_m / 2.0] * 3)
            T = _pose_from_spec(d["xyz_mm"], d.get("yaw_deg", 0.0))
            prim.set_local2world_mat(T)
            place_on_surface(prim, float(d["xyz_mm"][2]) * MM)
            dmat = bproc.material.create(f"distractor_{idx}")
            dmat.set_principled_shader_value(
                "Base Color", [float(v) for v in sm.srgb_to_linear(d["albedo_rgb"])] + [1.0])
            dmat.set_principled_shader_value("Specular IOR Level",
                                             DIELECTRIC_SPECULAR_LEVEL * reflectance_scale)
            prim.replace_materials(dmat)
            prim.set_cp("custom_class_id", -1)

        # Light: area luminaires (facing down, Blender's default) and the overhead
        for li in spec["lights"]:
            if li.get("type") != "area":
                raise ValueError(f"{spec_path.name}: light type {li.get('type')!r}; the hard "
                                 "profile renders area luminaires only")
            light = bproc.types.Light()
            light.set_type("AREA")
            light.blender_obj.data.shape = "RECTANGLE"
            light.blender_obj.data.size = float(li["size_mm"][0]) * MM
            light.blender_obj.data.size_y = float(li["size_mm"][1]) * MM
            light.set_location(np.asarray(li["position_mm"], dtype=float) * MM)
            light.set_energy(float(li["energy_w"]))
            light.set_color([float(v) for v in sm.light_rgb(li["color_temp_k"], cfg["white_k"])])
        set_overhead([0.0, 0.0, 0.0] if environment is None else environment["radiance_rgb"])

        # Camera (OpenCV convention in the spec, converted for Blender)
        cam = spec["camera"]
        intr = cam["intrinsics"]
        K = np.array([
            [intr["fx"], 0.0, intr["ppx"]],
            [0.0, intr["fy"], intr["ppy"]],
            [0.0, 0.0, 1.0],
        ])
        W, H = int(intr["width"]), int(intr["height"])
        bproc.camera.set_intrinsics_from_K_matrix(K, W, H)
        T_cv_m = np.asarray(cam["T_BC_mm"], dtype=float)
        T_cv_m[:3, 3] *= MM
        bproc.camera.add_camera_pose(_cv_to_blender_cam(T_cv_m))

        # Render + write
        # Segmentation is enabled HERE, once the scene exists. BlenderProc wires the
        # segmentation AOV into the materials that are present at the moment of this
        # call, so a mesh or a material created afterwards still renders in colour but
        # is absent from BOTH segmentation maps: every frame then yields an empty
        # label file, with nothing in the logs to say so.
        tree = bpy.context.scene.node_tree
        if tree is not None:
            for name in seg_nodes:
                tree.nodes.remove(tree.nodes[name])
        before = set() if tree is None else {n.name for n in tree.nodes}
        bproc.renderer.enable_segmentation_output(map_by=["instance", "custom_class_id"],
                                                  default_values={"custom_class_id": -1})
        seg_nodes = [n.name for n in bpy.context.scene.node_tree.nodes if n.name not in before]
        data = bproc.renderer.render()
        linear = np.asarray(data["colors"][0], dtype=np.float32)[..., :3]
        inst = np.asarray(data["instance_segmaps"][0])
        for attr in data["instance_attribute_maps"][0]:
            cls = int(attr.get("custom_class_id", -1))
            if cls >= 0:
                instances[int(attr["idx"])] = cls
        noise_rng = np.random.default_rng([int(spec.get("seed", 0)), idx, NOISE_STREAM_TAG])
        rgb = sm.apply_sensor(linear, cfg["sensor"], noise_rng, exposure_gain=exposure_gain)

        # A scene holding more lights or meshes than its spec asked for means the
        # per-scene reset leaked, and every later frame is lit by the frames before
        # it. Such a leak is easy to miss in the images, so it stops the run; so does
        # a compositor that grows from frame to frame.
        n_lights = len([o for o in bpy.data.objects if o.type == "LIGHT"])
        n_meshes = len(bproc.object.get_all_mesh_objects())
        want_meshes = len(static) + len(spec["objects"]) + len(spec.get("distractors", []))
        if n_lights != len(spec["lights"]) or n_meshes != want_meshes:
            raise RuntimeError(
                f"{stem}: scene has {n_lights} lights and {n_meshes} meshes, but the "
                f"spec asks for {len(spec['lights'])} and {want_meshes}; the "
                f"per-scene reset leaked objects from an earlier frame.")
        count = len(bpy.context.scene.node_tree.nodes)
        if n_nodes is None:
            n_nodes = count
        elif count != n_nodes:
            raise RuntimeError(f"{stem}: the compositor holds {count} nodes, the first frame of "
                               f"this run {n_nodes}: segmentation outputs pile up")

        write_atomic(out_dir / f"{stem}_rgb.png",
                     lambda t: Image.fromarray(rgb).save(t, format="PNG"))
        write_atomic(out_dir / f"{stem}_inst.png",
                     lambda t: Image.fromarray(inst.astype(np.uint16)).save(t, format="PNG"))
        if args.save_linear:
            def save_npy(t: Path) -> None:
                with t.open("wb") as f:
                    np.save(f, linear)
            write_atomic(out_dir / f"{stem}_linear.npy", save_npy)

        def save_meta(t: Path) -> None:
            with t.open("w", encoding="utf-8") as f:
                json.dump({"instances": {str(k): v for k, v in instances.items()},
                           "scene": spec_path.name, "spec_sha256": spec_sha,
                           "exposure_gain": exposure_gain}, f, indent=2)
        write_atomic(out_dir / f"{stem}_meta.json", save_meta)
        print(f"[{stem}] objects={len(spec['objects'])} "
              f"distractors={len(spec.get('distractors', []))} lights={n_lights}")

    finished = list(done)
    complete = set(done)
    for spec_path, spec, stem, spec_sha in batch:
        if stem in complete:
            continue
        try:
            render_frame(spec_path, spec, stem, spec_sha)
        except Exception as exc:  # noqa: BLE001  (any failure stops the batch, named)
            traceback.print_exc()
            for suffix in ("_rgb.png", "_inst.png", "_meta.json", "_linear.npy"):
                for path in (out_dir / f"{stem}{suffix}", out_dir / f"{stem}{suffix}.part"):
                    path.unlink(missing_ok=True)
            write_manifest(finished)
            print(f"RENDER STOPPED at {spec_path.name} ({stem}): {type(exc).__name__}: {exc}\n"
                  f"{len(set(finished))} of {len(batch)} frames are complete in {out_dir} and "
                  f"listed in {manifest_path.name}. Remove the cause and run the same command "
                  f"again: complete frames are skipped and rendering continues at {spec_path.name}.",
                  file=sys.stderr, flush=True)
            return 4
        finished.append(stem)
        complete.add(stem)
        write_manifest(finished)

    print(f"Rendered {len(batch) - len(done)} frames to {out_dir}, {len(done)} already complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
