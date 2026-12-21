# Tasks
<!-- Copied from TRI-ML/raiden-sim@6196eee4a378 docs/guide/tasks.md by scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->

Tasks are data, not code: `raiden_sim/tasks/<task>.yaml` names the scene's
objects, their materials and how they are placed. The nine benchmark tasks are
twins of the real stations' tasks:

| Task | Scene | Deformable or granular parts |
|---|---|---|
| `bike_rotor_tool_use` | Bike wheel with rotor and lock ring, Crombie tool | — |
| `build_sprinkler` | Sprinkler body, spring, cap | — |
| `clean_up_spill` | Mat, tipped mug, folded towel, coffee spill | Towel pad, spill field |
| `hang_mugs` | Mug tree and mugs | — |
| `make_coffee` | Coffee maker with lid and pod holder, pod, mug | — |
| `place_teabag_in_teapot` | Teapot, lid, plate, tea bag | Tea bag |
| `sort_utensils` | Cutlery tray, two each of four utensils | — |
| `sweep_beans` | Mat, dustpan, brush, about 16 beans | Bristles, beans |
| `toast_bread` | Sprung-lever toaster, cutting board, plate, bread slice | Bread slice |

`pick_cube`, a single 5 cm cube, is the smallest scene and the one the tests use.

## Initial conditions

Each benchmark task places its objects from an initial-condition bank fitted to
the real demonstrations, in the asset bundle: `ic_banks/<task>_id.json` (in
distribution) and `ic_banks/<task>_ood.json` (out of distribution), the 35
configurations of each that the stations' evaluations ran. The task loads
its ID bank; `--sim-seed n` selects configuration `n mod 35`, and every new
episode moves to the next one. Objects marked as resting on another (the bread
on its board) are placed on it, and objects the bank shows hanging (a mug on the
tree) start there.

The [sim station](station.md)'s panel switches between the ID and OOD banks
and places any configuration.

## Robots

| Robot | Model | Use |
|---|---|---|
| `yam_pro_finray` | i2rt YAM-Pro with Fin Ray fingers and ZED Mini wrist cameras | Every task |

Render meshes use 30° crease normals, and colours follow the station: near-black
housings, white link shells and grey TPU fingers. The wrist cameras use an
image-fitted calibration and are rendered with full pinhole intrinsics,
off-centre principal points included.

## Materials

Physical parameters of the deformable and contact-critical objects are
versioned files, `raiden_sim/materials/<name>/v<k>.yaml`, pinned by the
tasks. Released versions' physics (model, asset, parameters) is locked by
SHA-256 in `materials/LOCK.json`, and every episode records the reference and
hash of each material it used.

| Material | Version | Model | Status | Task |
|---|---|---|---|---|
| `bread_slice` | v10 | Elasto-plastic flex volume with a contact skin | Fitted to demos | `toast_bread` |
| `teabag` | v6 | Soft flex volume with a contact skin | Fitted to demos | `place_teabag_in_teapot` |
| `towel_bar_mop_folded` | v6 | Flex pad of the folded stack | Prior | `clean_up_spill` |
| `coffee_spill` | v4 | Spill field on the mat | Fitted to real setups | `clean_up_spill` |
| `mug_blue` | v1 | Rigid | Fitted to demos | `clean_up_spill` |
| `ceramic_mug` | v1 | Rigid | Prior | `hang_mugs` |
| `brush_bristles` | v1 | Bristle pad on the brush head | Prior | `sweep_beans` |
| `pinto_beans` | v2 | Free grains | Fitted to real setups | `sweep_beans` |

Deformables run on MuJoCo 4.0's flex elasto-plasticity in the same physics step
as the rigid scene.
