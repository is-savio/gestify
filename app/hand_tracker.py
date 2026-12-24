import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = str(Path(__file__).parent / "hand_landmarker.task")

FLIP= False
class HandTracker:
    """Wraps MediaPipe HandLandmarker. Call process(bgr_frame) -> list of 21 landmarks or None."""

    def __init__(self):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.start = time.time()
        self.last_ts = -1

    def process(self, bgr_frame):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int((time.time() - self.start) * 1000)
        if ts <= self.last_ts:            # timestamps must strictly increase
            ts = self.last_ts + 1
        self.last_ts = ts

        result = self.landmarker.detect_for_video(mp_image, ts)
        return result.hand_landmarks[0] if result.hand_landmarks else None

    def close(self):
        self.landmarker.close()

def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        return None
    if FLIP:
        frame = cv2.flip(frame, 1)
    return frame