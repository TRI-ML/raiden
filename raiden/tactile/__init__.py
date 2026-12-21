"""Tactile sensors, recorded alongside cameras and joints.

Independent of the sensor type:

- :mod:`.base`: :class:`~.base.TactileSensors`, the interface every type
  implements; :class:`~.base.TactileError`; the camera-vs-host clock offset
- :mod:`.config`: ``~/.config/raiden/tactile.json`` and the registry of types
- :mod:`.identify`: ``rd identify_tactile``, naming each device by pressing its pad
- :mod:`.convert`: a recording's tactile data (load, align to camera frame times,
  per-frame fields, full-rate streams)
- :mod:`.viz`: tactile panels in Rerun

Sensor types, one package each:

- :mod:`.opentac`: OpenTac skins on READOUT boards (the default)
"""
