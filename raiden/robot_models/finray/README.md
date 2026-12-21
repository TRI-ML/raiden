# Fin-Ray fingers for the YAM viewers

The YAM stations' grippers are i2rt's linear-4310 grippers with the stock jaws replaced by Fin-Ray fingers. These
meshes let rd's viewers (`--visualize` on teleop / record / replay / serve, and `rd visualize`) draw them. The model
is built by `raiden._xml_paths.get_yam_4310_finray_xml_path()`, which takes i2rt's YAM + linear-4310 model and swaps
each jaw's mesh for these three parts. Bodies, joints and sites are untouched, so the kinematics are i2rt's as
before.

| file | part |
| --- | --- |
| `i2rt_carriage_{left,right}_extracted.stl` | the moving carriage of each jaw, cut out of i2rt's stock finger meshes |
| `finray_adapter_mated.stl` | the adapter that bolts the finger to the carriage |
| `finray_mated.stl` | the short Fin-Ray finger, 37.4 x 50 x 75 mm (the same part as raiden-sim's `finray_short_mated.stl`) |

**Source:** raiden-sim-assets (Hugging Face `TRI-ML/raiden-sim-assets`, snapshot `6b2a143`), `robots/yam_pro_finray/assets`.
That's the corrected fitted assembly, from upstream i2rt `120c3c8` with the stock distal fingers removed.

**Placement:** the meshes are in metres, and each part sits where `yam_pro_finray.xml` has it with the arm at home and
the bases identified. The stations' wrist hand-eyes were fitted that way (station-calib, boards + fingers).
- Through those cameras, the fingers land 2.1–13.3 px (HD720) from SAM3's outlines of the real ones on the six wrist
  views, with overlap (IoU) 0.81–0.93.
- The stock jaws scored 13–27 px, IoU 0.42–0.60 (2026-11-18).
- The carriage STLs are already in the i2rt finger body's frame: at the identity they match i2rt's tip meshes to a
  median 0.16 mm. If the hand-eyes are re-fitted through this model, mounting the parts on the carriage is the
  consistent choice. It scored 4.5–16.9 px against today's hand-eyes.

**Which gripper:** `rig_config/gripper.json`, `{"gripper": "finray"}`, is the repo default.
- A station whose arms carry i2rt's stock parallel jaws sets `{"gripper": "linear_4310"}` in its own
  `~/.config/raiden/rig_config/gripper.json`.
- The `RAIDEN_GRIPPER` environment variable overrides both.
- `raiden._xml_paths.get_yam_xml_path(gripper, wrist_camera)` builds either model; see the Grippers section of
  `docs/guide/hardware.md` for what else follows the choice.
