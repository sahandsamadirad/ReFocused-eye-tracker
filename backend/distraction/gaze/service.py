"""GazeService — runs the camera loop in a background thread, holds latest state.

Other modules call `snapshot()` for the verdict dict; the MJPEG endpoint reads
`latest_jpeg()` for the annotated frame. No UI is opened from here.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import mediapipe as mp

from . import detector


class GazeService:
    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state: dict = {
            "looking": False,
            "face": False,
            "reason": "not_started",
        }
        self._latest_jpeg: Optional[bytes] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="GazeService"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._state)

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def _loop(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self._lock:
                self._state = {
                    "looking": False, "face": False,
                    "reason": "camera_unavailable",
                }
            return
        landmarker = detector.make_landmarker()
        t0 = time.time()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int((time.time() - t0) * 1000)
                result = landmarker.detect_for_video(mp_image, ts_ms)

                lm = result.face_landmarks[0] if result.face_landmarks else None
                info = detector.analyze(lm, w, h) if lm is not None else None

                state = self._build_state(info)
                annotated = detector.draw_overlay(frame, lm, info)
                ok_enc, buf = cv2.imencode(
                    ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75]
                )
                jpeg = buf.tobytes() if ok_enc else None

                with self._lock:
                    self._state = state
                    self._latest_jpeg = jpeg
        finally:
            cap.release()
            landmarker.close()

    @staticmethod
    def _build_state(info: Optional[dict]) -> dict:
        if info is None:
            return {"looking": False, "face": False, "reason": "no_face"}
        state = {
            "looking": bool(info["looking"]),
            "face": True,
            "yaw": round(info["yaw"], 3),
            "gaze_h": round(info["gaze_h"], 3),
            "gaze_v": round(info["gaze_v"], 3),
            "ear": round(info["ear"], 3),
            "head_ok": bool(info["head_ok"]),
            "gaze_h_ok": bool(info["gaze_h_ok"]),
            "gaze_v_ok": bool(info["gaze_v_ok"]),
            "eyes_open": bool(info["eyes_open"]),
        }
        if info["looking"]:
            state["reason"] = "looking"
        else:
            reasons = []
            if not info["eyes_open"]:  reasons.append("eyes_closed")
            if not info["head_ok"]:    reasons.append("head_turned")
            if not info["gaze_h_ok"]:  reasons.append("eyes_off_center")
            if not info["gaze_v_ok"]:  reasons.append("eyes_up" if info["gaze_v"] < 0 else "eyes_down")
            state["reason"] = "+".join(reasons)
        return state
