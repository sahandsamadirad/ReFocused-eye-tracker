"""Engine entry point — module-level singletons for the long-lived services."""

import os
from typing import Optional

from backend.distraction.gaze.service import GazeService

_gaze: Optional[GazeService] = None


def get_gaze_service() -> GazeService:
    global _gaze
    if _gaze is None:
        _gaze = GazeService(camera_index=int(os.environ.get("CAMERA_INDEX", "0")))
    return _gaze
