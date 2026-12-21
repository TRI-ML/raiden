from .base import Camera, CameraFrame

__all__ = ["Camera", "CameraFrame", "ZedCamera", "RealSenseCamera"]


def __getattr__(name: str):
    # Vendor SDKs load only when their camera is used, so station code imports
    # on machines without them (e.g. a laptop running the simulator).
    if name == "ZedCamera":
        from .zed import ZedCamera

        return ZedCamera
    if name == "RealSenseCamera":
        from .realsense import RealSenseCamera

        return RealSenseCamera
    raise AttributeError(f"module 'raiden.cameras' has no attribute {name!r}")
