import time
import numpy as np
import cv2
import mediapipe as mp
from features import normalize_landmarks
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"

# ---- 1. Configure the hand landmarker ----
options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,   # video = enables tracking between frames
    num_hands=1,                             # we only need one hand
    min_hand_detection_confidence=0.6,       # palm detector threshold
    min_hand_presence_confidence=0.6,        # is a hand still present in this region?
    min_tracking_confidence=0.6,             # below this, re-run palm detection
)
landmarker = vision.HandLandmarker.create_from_options(options)

# ---- 2. Open the camera ----
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open camera. Try index 1, or check permissions.")

start = time.time()
prev_time = start
printed_shape = False

while True:
    ok, frame = cap.read()          # ok = False if no frame was grabbed
    if not ok:
        break

    #frame = cv2.flip(frame, 1)      # mirror horizontally, so it behaves like a mirror
    h, w, _ = frame.shape           # rows first: height, width, channels

    if not printed_shape:
        print("frame shape:", frame.shape, "dtype:", frame.dtype)
        printed_shape = True

    # ---- 3. BGR -> RGB, then wrap in a MediaPipe image ----
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # ---- 4. Detect. VIDEO mode needs an increasing timestamp in milliseconds ----
    timestamp_ms = int((time.time() - start) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    # ---- 5. Draw landmarks manually ----
    if result.hand_landmarks:                    # empty list if no hand found
        hand = result.hand_landmarks[0]          # first (only) hand: list of 21 landmarks
        vec = normalize_landmarks(hand, w, h)
        print(np.round(vec[:6], 2))           # first 3 points (wrist, thumb CMC, thumb MCP)
        label = result.handedness[0][0]          # Category with .category_name and .score

        for idx, lm in enumerate(hand):
            px = int(lm.x * w)                   # normalized (0-1) -> pixels
            py = int(lm.y * h)
            cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)   # -1 = filled
            cv2.putText(frame, str(idx), (px + 6, py - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Exercise 5: inspect the index fingertip (landmark 8)
        # tip = hand[8]
        # print(f"idx8  x={tip.x:.3f} y={tip.y:.3f} z={tip.z:.3f} | "
        #       f"{label.category_name} ({label.score:.2f})")   

    # ---- 6. FPS counter ----
    now = time.time()
    fps = 1.0 / (now - prev_time) if now > prev_time else 0
    prev_time = now
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Hand viewer", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
landmarker.close()
cv2.destroyAllWindows()