# Hardware

--8<-- "assets/fig/station_overview.svg"

*The default station: two YAM arms with wrist cameras and base boards, the scene camera and the ego camera on desk
mounts.*

## Bill of materials

--8<-- "assets/fig/kit.svg"

Quantities are for a bimanual station; a single-arm station needs one of each per-arm item. You need one
[controller](controllers/index.md) per arm, of one kind; leader arms only for leader-follower control.

**Arms and controllers**

| Component | Qty | Notes | Link |
|---|---|---|---|
| YAM follower arm (standard, Pro or Ultra) | 2 | one per side | [i2rt.com](https://i2rt.com/products/yam-6-dof-arm) |
| YAM leader arm | 0–2 | [leader-follower control](controllers/leader.md) | [i2rt.com](https://i2rt.com/products/yam-leader) |
| 3Dconnexion SpaceMouse Compact | 0–2 | [SpaceMouse control](controllers/spacemouse.md) | [3dconnexion.com](https://3dconnexion.com/uk/product/spacemouse-compact/) |
| Meta Quest with hand controllers | 0–1 | [VR control](controllers/vr.md) | [meta.com](https://www.meta.com/quest/) |

**Cameras**

| Component | Qty | Notes | Link |
|---|---|---|---|
| ZED Mini | 2 | wrist cameras, one per follower arm | [stereolabs.com](https://www.stereolabs.com/store/products/zed-mini) |
| ZED 2i | 2 | the scene camera and the ego camera, on desk mounts | [stereolabs.com](https://www.stereolabs.com/store/products/zed-2i) |
| USB Type-C cable, 4 m | 2 | one per ZED Mini; shorter cables do not reach at full arm extension | [stereolabs.com](https://www.stereolabs.com/store/products/usb-type-c-cable) |
| Intel RealSense D400 series | 0+ | alternative wrist or scene camera, no GPU needed; see [Cameras](assembly.md#cameras) | [realsenseai.com](https://www.realsenseai.com/stereo-depth-cameras/) |

**Printed parts**

| Component | Qty | Material | Files |
|---|---|---|---|
| Wrist camera mount, mirrored pair | 2 | Onyx or any rigid filament | [mount](../assets/wrist_camera_mount.STL) · [mirrored](../assets/wrist_camera_mount_mirror.STL) |
| Wrist camera cable guard | 2 | same; fits both mounts | [cable guard](../assets/wrist_camera_cable_guard.STL) |
| M5 hex nut + M5 × 10 mm screw | 2 each | fasten the cable guard | [nut](https://www.mcmaster.com/90591A260/) · [screw](https://www.mcmaster.com/91290A224/) |
| Fin-ray finger | 4 | TPU 95A HF | [finray_short.STL](../assets/finray_short.STL) |
| Fin-ray adapter | 2 | PA6-CF | [finray_adapter.STL](../assets/finray_adapter.STL) |
| M3 × 0.8 mm socket head screws | 20 per arm | | [McMaster-Carr 91292A112](https://www.mcmaster.com/91292A112/) |
| Female hex standoffs | 4 per arm | | [McMaster-Carr 94868A713](https://www.mcmaster.com/94868A713/) |
| Friction sheet | 1 | on the fingers' contact faces | [Amazon](https://a.co/d/0iTBIF98) |
| FidEx base boards | 2 | matte PLA, white and black | [Calibration](calibration.md#step-1-mount-the-base-boards) |
| ChArUco board | 0–1 | only for the [ChArUco alternative](calibration_charuco.md) | [calib.io](https://calib.io/products/charuco-targets) |

**Safety**

| Component | Qty | Notes | Link |
|---|---|---|---|
| Linemaster Clipper foot switch + piggyback plug | 1 | [hard e-stop](safety.md#hard-e-stop): cuts the mains power of all arms; rated 20 A | [Grainger](https://www.grainger.com/product/LINEMASTER-Foot-Switch-Clipper-Series-2W808) · [Amazon](https://www.amazon.com/dp/B0DSFMBCPH) |
| PCsensor USB foot switch | 0–1 | [soft e-stop](safety.md#soft-e-stop) and take start | [Amazon](https://a.co/d/04osof8S) |

**PC**

| Component | Notes |
|---|---|
| Ubuntu PC with an NVIDIA GPU | the GPU is for ZED depth (ZED SDK, TRI Stereo, Fast Foundation Stereo); RealSense cameras need none. One CAN interface per arm, USB 3 for the cameras |

Next: [Assembly](assembly.md).
