import threading
import time

import cv2

from app.hand_tracker import HandTracker, read_frame


class CameraWorker:
    """Runs the camera + engine in a background thread and shares the latest results."""

    def __init__(self, engine,on_event=None):
        self.engine = engine
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.on_event = on_event
        self._thread = None
        self._jpeg = None                 # latest annotated frame, JPEG bytes
        self._state = {"hand": False, "raw": "none", "confidence": 0.0,
                       "candidate": "none", "pinch_dist": None,
                       "last_event": None, "event_id": 0, "event_time": None,"last_action":None}

    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.is_running():
            return
        self.engine.stab.reset()               # no stale frames from the last session
        self.engine.swipe.reset()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)       # wait until the camera is really released
        self._thread = None
        with self._lock:
            self._jpeg = None

    def note_action(self, text):
        with self._lock:
            self._state["last_action"] = text

    def get_jpeg(self):
        with self._lock:
            return self._jpeg

    def get_state(self):
        with self._lock:
            return dict(self._state)       # a copy, so callers can't modify ours

    def _loop(self):
        tracker = HandTracker()            # created in this thread, used only here
        cap = cv2.VideoCapture(0)
        try:
            while not self._stop.is_set():
                frame = read_frame(cap)
                if frame is None:
                    time.sleep(0.05)
                    continue
                h, w, _ = frame.shape

                hand = tracker.process(frame)
                r = self.engine.update(hand, w, h)

                if r["event"] and self.on_event:
                    self.on_event(r["event"])      # must return fast: it only queues work
                if hand:
                    for lm in hand:
                        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

                # Mirror a COPY for display only; draw text AFTER the flip or it reads backwards.
                display = cv2.flip(frame, 1)
                cv2.putText(display, f"{r['candidate']} ({r['confidence']:.2f})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                ok, buf = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 80])

                with self._lock:
                    if ok:
                        self._jpeg = buf.tobytes()
                    s = self._state
                    s.update(hand=r["hand"], raw=r["raw"], confidence=r["confidence"],
                             candidate=r["candidate"], pinch_dist=r["pinch_dist"])
                    if r["event"]:
                        s["last_event"] = r["event"]
                        s["event_id"] += 1
                        s["event_time"] = time.time()
        finally:
            cap.release()
            tracker.close()