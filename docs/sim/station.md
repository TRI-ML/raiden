# Running a sim station
<!-- Copied from TRI-ML/raiden-sim@6196eee4a378 docs/guide/station.md by scripts/sync_sim_docs.py. Edit it in raiden-sim, not here. -->

`raiden-sim station` keeps one simulated station running, as a real one does, and
serves its page:

```bash
raiden-sim station --task toast_bread     # page at http://127.0.0.1:8090
```

`--port` moves the page, `--renderer` picks the camera renderer, and `--data-dir`
is where the panel's commands record (`./data`).

## The panel

- **Station**: the task (the nine benchmark tasks first) and its initial
  condition: the ID or OOD bank, one of its 35 configurations, and whether each
  new episode takes the next one or the same one. Pause and Resume stop and
  restart the physics.
- **Camera window**: the four cameras in a floating window; its corner resizes it.
- **Commands**: each runs as its own `rd ... --sim` process. The panel shows its
  command line and output, keys for its prompts, and Stop (Ctrl+C).

| Command | Runs |
|---|---|
| Teleop | `rd teleop` with the chosen controller: mouse gizmos in the 3D view, leader arms, SpaceMouse, VR or GELLO |
| Record | `rd record`, with the task and operator filled in |
| Serve | `rd serve` on a port, for a policy client |
| Serve + record | `rd serve --record-dir`: also records the served rollouts, one folder per run: `<data-dir>/served/0000`, `0001`, ... |
| Calibrate | `rd calibrate --method fidex` on the rendered base boards, optionally with `--update-wrists` |
| Policy | `raiden-sim policy`: a released model drives the station ([Policies](policies.md)) |

## From a terminal

The same commands typed in a terminal attach to the running station instead of
building a world of their own:

```bash
rd record --sim --control viser --task ToastBread --teacher me
rd serve --sim --action-type joint --record-dir data/rollouts/0000
```

An attached command uses the station's task, arms and cameras. When it exits,
however it exits, its arms hold where they are and the station keeps running.
`--sim-station false` builds a separate world instead.
