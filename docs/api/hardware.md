# Hardware backends

Where Raiden's arms and cameras come from. The physical station is the
default; `rd --sim` selects the simulator from the separate `raiden-sim`
package. See the [Simulation guide](../sim/index.md).

## Backend contract

::: raiden.hardware.backend

## Selection

::: raiden.hardware.registry

## Command-line options

::: raiden.hardware.options

## Recorded camera formats

::: raiden.cameras.formats

## VR sources

A VR source feeds `--control vr`. A package registers a factory for one under
the `raiden.vr_sources` entry point:

```toml
[project.entry-points."raiden.vr_sources"]
my_runtime = "my_package.vr:MyRuntimeSource"
```

::: raiden.control.vr.source

### Meta Quest

::: raiden.control.vr.quest
