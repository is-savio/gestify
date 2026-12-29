import cv2

from app.gesture_engine import GestureEngine, N_FRAMES
from app.hand_tracker import HandTracker, read_frame

tracker = HandTracker()
engine = GestureEngine()
cap = cv2.VideoCapture(0)
last_event, event_age = "", 0

while True:
    frame = read_frame(cap)
    if frame is None:
        break
    h, w, _ = frame.shape

    hand = tracker.process(frame)
    r = engine.update(hand, w, h)

    if r["event"]:
        last_event, event_age = r["event"], 45          # show for ~45 frames
        print("EVENT:", r["event"])

    if hand:
        for lm in hand:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

    pdist = f"{r['pinch_dist']:.2f}" if r["pinch_dist"] is not None else "-"
    lines = [
        f"raw: {r['raw']} ({r['confidence']:.2f})",
        f"candidate: {r['candidate']}  streak {r['streak']}/{N_FRAMES}",
        f"pinch_dist: {pdist}",f"blocked by: {r['reason'] or '-'}",
    ]
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if event_age > 0:
        cv2.putText(frame, f"EVENT: {last_event}", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        event_age -= 1

    cv2.imshow("Live gestures", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
tracker.close()
cv2.destroyAllWindows()