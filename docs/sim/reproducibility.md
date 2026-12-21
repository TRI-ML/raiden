# Reproducibility
<!-- Copied from TRI-ML/raiden-sim@6196eee4a378 docs/guide/reproducibility.md by scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->

## Pinned

* **Physics**: MuJoCo 4.0.0 exactly. i2rt pins 3.3.5 for the leader arms'
  gravity compensation; `[tool.uv] override-dependencies` replaces it, and
  i2rt's kinematics and gravity-compensation tests pass on 4.0. With pip,
  install i2rt with `--no-deps`.
* **Assets**: the Hugging Face dataset `TRI-ML/raiden-sim-assets` at the tag
  pinned, with its manifest's SHA-256, in `raiden_sim/assets.py`. Every file is
  checked against the manifest before use, and only the files a task needs are
  downloaded. Each object keeps its mass, friction and licence in
  `object.json`.
* **Tasks and initial conditions**: `raiden_sim/tasks/*.yaml` and the
  bundle's `ic_banks/`, hashed per episode.
* **Materials**: versioned files locked by SHA-256 in `materials/LOCK.json`
  ([Tasks](tasks.md#materials)).

## Recorded

Every episode's `metadata.json` gains a `hardware` record with the raiden-sim
version and git commit, the MuJoCo version, the asset revision and manifest
hash, a hash per asset component, the task hash, each material's reference and
hash, the SHA-256 of the compiled model, the physics options, and the layout
seed and initial-condition configuration.

## Known gaps

* **Small kinematic gap to Raiden's model.** Raiden's FK, IK and gravity
  compensation use i2rt's YAM model. The YAM-Pro's joint axes match it within
  1 mm for joints 2 to 4 and 5 mm for joints 5 and 6, so converted wrist-camera
  poses are exact at the wrist-calibration pose and drift by at most about
  3.7 mm over an episode. `tests/test_world.py` pins the bound.
* **Real-time stepping.** `rd --sim` commands step the physics against the wall
  clock, so two runs of the same policy on the same initial condition can differ
  slightly. [`raiden-sim policy`](policies.md) steps in lockstep with rendering
  and inference instead.
* **GPU rendering.** Cycles with denoising differs slightly between GPUs and
  drivers.
