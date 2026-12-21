# OpenTac sensor viewer (vendored)

`opentac_view.py` and `opentac_device.py`, unmodified, from the `viewer/` of the
OpenTac sensor code, which is not public: the OpenTac author provided them (copied
2026-10-07). They are MIT licensed; see `LICENSE`.

`raiden/tactile/opentac/preview.py` draws each tactile sensor with `opentac_view.py`
(`display_manifest`, `ShearField`, `build_figure`). `opentac_view.py` imports
`opentac_device.py` when it loads. raiden does not read the boards with
`opentac_device.py`.

To update, copy the two files over again and keep them unmodified.
