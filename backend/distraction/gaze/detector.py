"""Pure gaze analysis — frame landmarks → verdict. No webcam, no threads.

`make_landmarker()` builds a MediaPipe FaceLandmarker.
`analyze(landmarks, w, h)` returns the verdict dict.
`draw_overlay(frame, lm, info)` paints iris markers + label for the preview stream.
"""

import os

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# face_landmarker.task lives at the project root, three levels up from this file
_DEFAULT_MODEL = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "face_landmarker.task")
)
MODEL_PATH = os.environ.get("FACE_LANDMARKER_MODEL", _DEFAULT_MODEL)

L_IRIS, R_IRIS = 468, 473
L_EYE_OUTER, L_EYE_INNER = 33, 133
L_EYE_TOP, L_EYE_BOTTOM = 159, 145
R_EYE_OUTER, R_EYE_INNER = 263, 362
R_EYE_TOP, R_EYE_BOTTOM = 386, 374
NOSE_TIP = 1

YAW_THRESH = 0.13       # roll-invariant: nose offset projected onto eye line
GAZE_H_THRESH = 0.18    # horizontal iris drift from eye center
GAZE_V_THRESH = 0.13    # vertical iris drift from eye-corner midline
EAR_THRESH = 0.17


def _pt(lm, idx, w, h):
    return np.array([lm[idx].x * w, lm[idx].y * h])


def make_landmarker():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def analyze(lm, w, h):
    nose = _pt(lm, NOSE_TIP, w, h)
    leo = _pt(lm, L_EYE_OUTER, w, h)
    reo = _pt(lm, R_EYE_OUTER, w, h)

    # Build a roll-invariant face frame: yaw measured along the eye line,
    # not along the screen's x-axis. Decouples head turn from head tilt.
    eye_vec = reo - leo
    eye_dist = float(np.linalg.norm(eye_vec)) + 1e-6
    eye_unit = eye_vec / eye_dist
    eye_mid = (leo + reo) / 2
    nose_offset = nose - eye_mid
    yaw = float(np.dot(nose_offset, eye_unit) / eye_dist)

    def gaze_h(iris, inner, outer):
        ix = _pt(lm, iris, w, h)[0]
        a = _pt(lm, inner, w, h)[0]
        b = _pt(lm, outer, w, h)[0]
        lo, hi = min(a, b), max(a, b)
        return (ix - lo) / (hi - lo + 1e-6)

    def gaze_v(iris, inner, outer):
        """Iris y vs eye-corner midline, normalized by eye width.
        Eye corners barely move when you look up/down (eyelids do), so they're
        a stable reference: negative ⇒ iris above corners ⇒ looking up.
        """
        ip = _pt(lm, iris, w, h)
        inner_pt = _pt(lm, inner, w, h)
        outer_pt = _pt(lm, outer, w, h)
        corner_mid_y = (inner_pt[1] + outer_pt[1]) / 2
        eye_w = np.linalg.norm(outer_pt - inner_pt) + 1e-6
        return (ip[1] - corner_mid_y) / eye_w

    gh = (gaze_h(L_IRIS, L_EYE_INNER, L_EYE_OUTER)
          + gaze_h(R_IRIS, R_EYE_INNER, R_EYE_OUTER)) / 2
    gv = (gaze_v(L_IRIS, L_EYE_INNER, L_EYE_OUTER)
          + gaze_v(R_IRIS, R_EYE_INNER, R_EYE_OUTER)) / 2

    def ear(top, bot, inner, outer):
        v = np.linalg.norm(_pt(lm, top, w, h) - _pt(lm, bot, w, h))
        hd = np.linalg.norm(_pt(lm, inner, w, h) - _pt(lm, outer, w, h))
        return v / (hd + 1e-6)

    eye_avg = (ear(L_EYE_TOP, L_EYE_BOTTOM, L_EYE_INNER, L_EYE_OUTER)
               + ear(R_EYE_TOP, R_EYE_BOTTOM, R_EYE_INNER, R_EYE_OUTER)) / 2

    head_ok = abs(yaw) < YAW_THRESH
    gaze_h_ok = abs(gh - 0.5) < GAZE_H_THRESH
    gaze_v_ok = abs(gv) < GAZE_V_THRESH
    eyes_open = eye_avg > EAR_THRESH

    return {
        "looking": head_ok and gaze_h_ok and gaze_v_ok and eyes_open,
        "head_ok": head_ok,
        "gaze_h_ok": gaze_h_ok,
        "gaze_v_ok": gaze_v_ok,
        "eyes_open": eyes_open,
        "yaw": yaw,
        "gaze_h": float(gh),
        "gaze_v": float(gv),
        "ear": float(eye_avg),
    }


def draw_overlay(frame, lm, info):
    h, w = frame.shape[:2]
    label, color = "NO FACE", (60, 60, 200)
    if info is not None:
        if info["looking"]:
            label, color = "LOOKING AT SCREEN", (60, 200, 60)
        else:
            reasons = []
            if not info["eyes_open"]:  reasons.append("eyes closed")
            if not info["head_ok"]:    reasons.append("head turned")
            if not info["gaze_h_ok"]:  reasons.append("eyes off-center")
            if not info["gaze_v_ok"]:  reasons.append("looking up" if info["gaze_v"] < 0 else "looking down")
            label = "NOT LOOKING — " + ", ".join(reasons)
            color = (60, 60, 200)
    if lm is not None:
        for idx in (L_IRIS, R_IRIS):
            cv2.circle(frame, tuple(_pt(lm, idx, w, h).astype(int)),
                       3, (0, 255, 255), -1)
        for idx in (L_EYE_INNER, L_EYE_OUTER, R_EYE_INNER, R_EYE_OUTER):
            cv2.circle(frame, tuple(_pt(lm, idx, w, h).astype(int)),
                       2, (255, 200, 0), -1)
    cv2.rectangle(frame, (0, 0), (w, 40), color, -1)
    cv2.putText(frame, label, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame
