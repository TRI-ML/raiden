# ZED Mini wrist cameras for the YAM viewers

Each YAM station arm carries a ZED Mini wrist camera on a mount clamped to the gripper housing (link 6). The left and
right mounts are different parts, and the right camera is mounted upside down. These meshes let rd's viewers draw them:
`raiden._xml_paths.get_yam_xml_path(gripper, side)` adds that arm's camera and mount to link 6 of the viewer model,
with either gripper (the mount clamps to the gripper housing, which both share). Bodies, joints and sites are
unchanged.

| file | part |
| --- | --- |
| `zed_mini.stl` | the ZED Mini body (both arms) |
| `zed_mounter_left.stl`, `zed_mounter_right.stl` | each arm's mount |

**Source:** raiden-sim-assets 0.3.0 (Hugging Face `TRI-ML/raiden-sim-assets`), `robots/yam_pro_finray/assets`,
`original_zed_mini.stl` and `original_zed_mounter_{left,right}.stl`. They were decimated for the silhouette renderer
(fast-simplification):
- ZED Mini: 32,892 to 10,428 faces, within 0.83 mm of the original (p99 0.25 mm).
- Mounts: 49,994 / 49,998 to 8,668 / 8,396 faces, within 1.06 / 1.03 mm.

**Placement:** each part sits where `yam_pro_finray.xml` (geoms `wristcam_body_*`, `wristcam_mount_*`) has it with the
arm at home and the bases identified. That is how the Fin-Ray parts are placed (see `../finray/README.md`). i2rt's
link 6 sits 4.6 mm from yam_pro_finray's at home, and the parts follow yam_pro_finray.

**Hidden in their own view:** a camera sits inside its own body and never sees its own mount. So the contour renderer
leaves an arm's camera and mount out of that arm's wrist view (`contours(..., wrist=side)`), and draws them in every
other view.

**How close to the real cameras:** the calibrated optical centres (the wrist hand-eyes) sit 3-22 mm and 0.4-8 deg
from the CAD's image-fitted cameras: 9 / 12 mm at taro, 3 / 16 mm at yukon and 9 / 22 mm at russet (left / right).
- On taro's ego frames the drawn cameras land on the real ones to about 20-30 px (HD1080), from home to the wrist
  route's pose 5 (2026-11-22).
- The cable and its plug are not modelled.
