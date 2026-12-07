# models

| Path | Contents |
|---|---|
| `worktable.stl`, `pedestal.stl`, `gripper.stl`, `floor.stl` | Cell meshes; `scripts/gen_primitive_meshes.py` regenerates them and the demo tray (`--only` picks one) |
| `gp7_links/` | The seven link meshes of the Yaskawa GP7 used by the URDF chain, from ROS-Industrial (BSD-3-Clause, see `gp7_links/LICENSE`) |
| `objects/` | Meshes of the five part classes (the carton class has two meshes): `carton_large`, `carton_small`, `plastic_box`, `wood_box`, `metal_box` and `inox_box` |
| `textures/` | Measured top-face textures of `carton_large`, `carton_small`, `plastic_box` and `wood_box` for the anchored recipe |

The part meshes are built from caliper measurements by `scripts/gen_product_meshes.py`. The carton
class has two sizes (180 x 120 x 120 mm and 180 x 100 x 80 mm). The metal box has rounded vertical
corners (radius 28.8 mm, measured on the training labels); the other parts are square boxes.
`objects/` also holds `tray`, `bottle`, `cup` and `bolt`, the defaults of the simulated demo cell.

Each textured part has 21 to 24 PNG files, cut from training images only. `textures/manifest.json`
lists every file with its SHA-256, source image and pose, and `textures/candidates.json` lists
every candidate image with the reason it was dropped. To build them again from the labeled real
images of the Zenodo record, after converting the WebP images to PNG:

```
python scripts/make_top_textures.py --yolo DTwinGP7-data/real
```

The detector weights are not stored here; the README at the repository root says where to get them.
`ObjectDetector` loads `.pt` and `.onnx` files; both go through Ultralytics, which needs PyTorch (the
CPU build is enough). In simulation (`--mode sim`) the cell uses a mock detector and needs no weight
file.
