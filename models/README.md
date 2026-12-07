# models

| Path | Contents |
|---|---|
| `worktable.stl`, `pedestal.stl`, `gripper.stl`, `floor.stl` | Cell meshes; `scripts/gen_primitive_meshes.py` regenerates them and the demo tray (`--only` picks one) |
| `gp7_links/` | The seven link meshes of the Yaskawa GP7 used by the URDF chain, from ROS-Industrial (BSD-3-Clause, see `gp7_links/LICENSE`) |
| `objects/` | Meshes of the five part classes (the carton class has two meshes): `carton_large`, `carton_small`, `plastic_box`, `wood_box`, `metal_box` and `inox_box` |
| `textures/` | Measured top-face textures of `carton_large`, `carton_small`, `plastic_box` and `wood_box` for the anchored recipe |
| `e2_seed1_best.pt`, `e3_anchored.pt`, `e3_wide.pt` | The three deployed YOLOv8s-seg checkpoints (see below) |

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

The checkpoints are the unchanged `best.pt` files of their training runs, also published in
`weights.zip` of the Zenodo record. The metadata file of every cell run in `cell_records.zip`
records the SHA-256 of the checkpoint it used (`provenance.model.sha256`):

- `e2_seed1_best.pt`: `52e25b0349d1586b45f7a0077e4b38479d845621435e85722555ea65cf5e702a`
- `e3_anchored.pt`: `6d5e2d7bf969f05163a325d2c10d582302850ca0f893f737fc8dce45902a9f95`
- `e3_wide.pt`: `311af74bdcc3a27e1b398058492a81acbf2c00fbe9d27c90439ac9f6025bd2cd`

`ObjectDetector` loads `.pt` and `.onnx` files; both go through Ultralytics, which needs PyTorch (the
CPU build is enough). In simulation (`--mode sim`) the cell uses a mock detector and needs no weight
file.
