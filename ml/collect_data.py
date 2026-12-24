import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2

from features import normalize_landmarks
from hand_tracker import HandTracker

LABELS = {
    ord("1"): "open_palm",
    ord("2"): "thumbs_up",
    ord("3"): "two_fingers",
    ord("4"): "pinch",
    ord("5"): "none",
}
CSV_PATH = Path(__file__).parent / "dataset.csv"
N_FEATURES = 63  # 21 landmarks * (x, y, z)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True, help="e.g. s1, s2, s3")
    parser.add_argument("--every", type=int, default=2,
                        help="save every Nth frame while recording (reduces near-duplicates)")
    args = parser.parse_args()

    # Write the header only if the file doesn't exist yet
    new_file = not CSV_PATH.exists()
    f = open(CSV_PATH, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        header = ["label", "session"] + [f"{axis}{i}" for i in range(21) for axis in "xyz"]
        writer.writerow(header)          # x0,y0,z0,x1,y1,z1,...

    tracker = HandTracker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    current_label = None
    recording = False
    frame_count = 0
    counts = Counter()

    print("Keys: 1-5 choose label | SPACE start/stop recording | q quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        hand = tracker.process(frame)

        if hand:
            for lm in hand:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

            frame_count += 1
            if recording and current_label and frame_count % args.every == 0:
                vec = normalize_landmarks(hand, w, h, use_z=True)   # 63 numbers
                assert vec.shape[0] == N_FEATURES
                writer.writerow([current_label, args.session] + vec.tolist())
                counts[current_label] += 1

        # ---- on-screen status ----
        status = "REC" if recording else "paused"
        color = (0, 0, 255) if recording else (200, 200, 200)
        cv2.putText(frame, f"label: {current_label} [{status}]", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"hand: {'yes' if hand else 'NO'}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        for i, name in enumerate(LABELS.values()):
            cv2.putText(frame, f"{name}: {counts[name]}", (10, 90 + 22 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow("Collect data", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in LABELS:
            current_label = LABELS[key]
            recording = False          # always pause when switching label
        elif key == ord(" "):
            recording = not recording

    f.close()
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()
    print("This run saved:", dict(counts))


if __name__ == "__main__":
    main()