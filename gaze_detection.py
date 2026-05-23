"""Webcam gaze detection — decides if the user is looking at the screen.

Uses MediaPipe Tasks FaceLandmarker (478 landmarks incl. iris). Detection:
  - Head yaw  : horizontal offset of nose tip from the midpoint between the
                two eye outer corners, normalized by eye-to-eye distance.
  - Eye gaze  : horizontal position of each iris between its eye corners.
  - Eyes open : EAR (eye aspect ratio) for each eye.

Looking-at-screen = face found AND head roughly frontal AND irises centered
AND eyes open. Press 'q' in the preview window to quit.
"""

import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(__file__), "face_landmarker.task")

L_IRIS, R_IRIS = 468, 473
L_EYE_OUTER, L_EYE_INNER = 33, 133
L_EYE_TOP, L_EYE_BOTTOM = 159, 145
R_EYE_OUTER, R_EYE_INNER = 263, 362
R_EYE_TOP, R_EYE_BOTTOM = 386, 374
NOSE_TIP = 1

YAW_THRESH = 0.13
GAZE_THRESH = 0.18
EAR_THRESH = 0.17


def pt(lm, idx, w, h):
    return np.array([lm[idx].x * w, lm[idx].y * h])


def analyze(lm, w, h):
    nose = pt(lm, NOSE_TIP, w, h)
    leo = pt(lm, L_EYE_OUTER, w, h)
    reo = pt(lm, R_EYE_OUTER, w, h)
    eye_mid_x = (leo[0] + reo[0]) / 2
    eye_w = abs(leo[0] - reo[0]) + 1e-6
    yaw = (nose[0] - eye_mid_x) / eye_w

    def gaze_h(iris, inner, outer):
        ix = pt(lm, iris, w, h)[0]
        a = pt(lm, inner, w, h)[0]
        b = pt(lm, outer, w, h)[0]
        lo, hi = min(a, b), max(a, b)
        return (ix - lo) / (hi - lo + 1e-6)

    gh = (gaze_h(L_IRIS, L_EYE_INNER, L_EYE_OUTER)
          + gaze_h(R_IRIS, R_EYE_INNER, R_EYE_OUTER)) / 2

    def ear(top, bot, inner, outer):
        v = np.linalg.norm(pt(lm, top, w, h) - pt(lm, bot, w, h))
        hd = np.linalg.norm(pt(lm, inner, w, h) - pt(lm, outer, w, h))
        return v / (hd + 1e-6)

    eye_avg = (ear(L_EYE_TOP, L_EYE_BOTTOM, L_EYE_INNER, L_EYE_OUTER)
               + ear(R_EYE_TOP, R_EYE_BOTTOM, R_EYE_INNER, R_EYE_OUTER)) / 2

    head_ok = abs(yaw) < YAW_THRESH
    gaze_ok = abs(gh - 0.5) < GAZE_THRESH
    eyes_open = eye_avg > EAR_THRESH

    return {
        "looking": head_ok and gaze_ok and eyes_open,
        "head_ok": head_ok,
        "gaze_ok": gaze_ok,
        "eyes_open": eyes_open,
        "yaw": yaw,
        "gaze_h": gh,
        "ear": eye_avg,
    }


def make_landmarker():
    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (grant camera permission to your terminal app)")

    landmarker = make_landmarker()
    t0 = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((time.time() - t0) * 1000)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            label, color, info = "NO FACE", (60, 60, 200), None
            if result.face_landmarks:
                lm = result.face_landmarks[0]
                info = analyze(lm, w, h)
                if info["looking"]:
                    label, color = "LOOKING AT SCREEN", (60, 200, 60)
                else:
                    reasons = []
                    if not info["eyes_open"]: reasons.append("eyes closed")
                    if not info["head_ok"]:   reasons.append("head turned")
                    if not info["gaze_ok"]:   reasons.append("eyes off-center")
                    label = "NOT LOOKING — " + ", ".join(reasons)
                    color = (60, 60, 200)
                for idx in (L_IRIS, R_IRIS):
                    cv2.circle(frame, tuple(pt(lm, idx, w, h).astype(int)),
                               3, (0, 255, 255), -1)
                for idx in (L_EYE_INNER, L_EYE_OUTER, R_EYE_INNER, R_EYE_OUTER):
                    cv2.circle(frame, tuple(pt(lm, idx, w, h).astype(int)),
                               2, (255, 200, 0), -1)

            cv2.rectangle(frame, (0, 0), (w, 60), color, -1)
            cv2.putText(frame, label, (12, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if info is not None:
                txt = f"yaw={info['yaw']:+.2f}  gaze={info['gaze_h']:.2f}  ear={info['ear']:.2f}"
                cv2.putText(frame, txt, (12, h - 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            cv2.imshow("Gaze Detector — press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    run()
