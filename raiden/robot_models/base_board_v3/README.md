# v3 base boards

The YAM stations' calibration boards are the v3 boards (2026-09-01 CAD). Each one hooks over its arm's base plate and
is located by two 5.5 mm pins in the plate's round hole and slot. The fidex calibration solves each arm's base from its
board's markers (`raiden.calibration.boards`). These meshes let the contour overlay
(`rd teleop / record / replay / serve --visualize`, `raiden.viz_utils.BimanualContourRenderer`) draw them.

| file | part | `raiden.robot_models.path` |
| --- | --- | --- |
| `yam_base_board_v3_left.stl` | left arm's board (arm 2, IDs 226-234): bracket, marker insert and marker square | `("board", "left")` |
| `yam_base_board_v3_right.stl` | right arm's board (arm 1, IDs 217-225) | `("board", "right")` |
| `marker_sheet_left.png` | the left board's 3x3 ArUco grid (6x6 dictionary, IDs 226-234) | `("board", "marker_left")` |
| `marker_sheet_right.png` | the right board's grid (IDs 217-225) | `("board", "marker_right")` |

**Marker sheets:** 1200 x 1200 px at 326 dpi, so they print 93.54 mm across (`boards.BOARD_LENGTH`) at 100 % scale.
The markers run edge to edge: leave the paper's white margin around them as the quiet zone. They are
`boards.board_grid(name).generateImage((1200, 1200))`. The left board is mounted mirrored across the base's x axis on
the YAM stations (`boards.load_bimanual_configs(left_board_mount="mirrored")`, the default).

**Source:** raiden-sim-assets 0.3.0 (Hugging Face `TRI-ML/raiden-sim-assets`), `stations/yam_default/meshes`,
`board_{left,right}_{bracket,insert,markers}.obj`. They are moved onto their pins as raiden-sim 134b8ee does
(`world.BOARD_PIN_CORRECTION`). Then they are brought into each arm's base frame (i2rt's, at the bottom of the base
housing) through the station's arm mounts.

**Frame:** each mesh is in its board's ArUco frame (metres), the frame the calibration solves the marker in.
- That frame is `raiden.calibration.boards.link_to_aruco_transform` at the v3 `aruco_offset_pos` (cb5bba3).
- `link_to_aruco_transform` is expressed in the calibration model's base frame. `base_frame.LEGACY_TO_RUNTIME` moves
  it into i2rt's base frame.
- The renderer puts each mesh at that pose, so the board is drawn exactly where the calibration puts the marker.

**Checks (2026-11-22):**
- The pinned CAD's marker square lands 0.03 mm from the solver's marker pose, so the pins and cb5bba3's offsets agree.
  The square measures 93.54 mm across, the board's `board_length`.
- The board's underside sits 0.3 mm above the base housing's bottom, i.e. on the table.
- The previous overlay placed the v2 mount and marker plane in the calibration model's frame. That frame sits 10 mm
  above the one the arms and cameras are drawn in, so the boards were drawn 10 mm low.
- Projected onto taro's 2026-11-20 route frames, the marker square lands 0.8-1.0 px (ego) and 1.2-1.6 px (scene) from
  the detected markers (HD1080, medians). The old placement was 3.8-4.4 px and 10.4 px.
