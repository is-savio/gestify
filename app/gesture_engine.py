import time
from collections import deque,Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import normalize_landmarks

MODEL_FILE = Path(__file__).parent / "gesture_model.joblib"

PINCH_T = 0.28                      # your chosen threshold (palm lengths)
CONF = {"open_palm": 0.60, "thumbs_up": 0.60, "two_fingers": 0.60, "pinch": 0.60}
DEFAULT_CONF = 0.60
N_FRAMES = 8                        # consecutive frames needed
COOLDOWN = 1.0                      # seconds between events
GLITCH_LIMIT = 6.0                  # |feature| above this = broken frame (tiny-scale blowup)

# +1: swipe fires when x INCREASES (raw, non-mirrored camera: user's left = screen right)
# -1: swipe fires when x DECREASES (mirrored feed)
SWIPE_SIGN = +1
from collections import Counter, deque

class Stabilizer:
    """Fire when a gesture holds `needed` votes in the last `window` frames."""

    def __init__(self, window=10, needed=7, cooldown=COOLDOWN, rearm_below=3):
        self.window, self.needed = window, needed
        self.cooldown, self.rearm_below = cooldown, rearm_below
        self.last_fire = -1e9
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=self.window)
        self.fired_g = None          # gesture that already fired in this hold
        self.cand, self.count = "none", 0

    def update(self, candidate, now):
        self.hist.append(candidate)
        counts = Counter(c for c in self.hist if c != "none")

        # re-arm once the fired gesture fades from the window (hand released)
        if self.fired_g and counts[self.fired_g] < self.rearm_below:
            self.fired_g = None

        if not counts:
            self.cand, self.count = "none", 0
            return None

        g, votes = counts.most_common(1)[0]
        self.cand, self.count = g, votes          # engine uses these for the display

        if votes >= self.needed and g != self.fired_g and now - self.last_fire >= self.cooldown:
            self.fired_g = g
            self.last_fire = now
            return g
        return None

class SwipeDetector:
    """Detects a fast leftward movement of the RAW wrist x (fraction of frame width)."""

    def __init__(self, window=0.5, min_dist=0.25, cooldown=1.0):
        self.window, self.min_dist, self.cooldown = window, min_dist, cooldown
        self.buf = deque()                  # (time, x)
        self.last_fire = -1e9

    def reset(self):
        self.buf.clear()

    def update(self, x, now):
        self.buf.append((now, x))
        while self.buf and now - self.buf[0][0] > self.window:
            self.buf.popleft()

        if now - self.last_fire < self.cooldown:
            return False

        if SWIPE_SIGN > 0:
            moved = x - min(px for _, px in self.buf)    # rose from its recent minimum
        else:
            moved = max(px for _, px in self.buf) - x    # fell from its recent peak

        if moved > self.min_dist:
            self.last_fire = now
            self.buf.clear()
            return True
        return False
    
    def moving_fast(self, now, span=0.2, dist=0.08):
        recent = [px for t, px in self.buf if now - t <= span]
        return len(recent) >= 2 and abs(recent[-1] - recent[0]) > dist


class GestureEngine:
    def __init__(self):
        saved = joblib.load(MODEL_FILE)
        self.model = saved["model"]
        self.use_z = saved["use_z"]
        self.model.set_params(n_jobs=1)
        self.classes = list(saved["classes"])
        axes = "xyz" if self.use_z else "xy"
        self.columns = [f"{a}{i}" for i in range(21) for a in axes]   # same names as training
        self.stride = 3 if self.use_z else 2
        self.stab = Stabilizer()
        self.swipe = SwipeDetector()
        self.lock_until = 0.0

    def classify(self, hand, w, h):
        """Stateless: landmarks -> per-frame prediction. No smoothing, no events."""
        vec = normalize_landmarks(hand, w, h, use_z=self.use_z)
        if np.abs(vec).max() > GLITCH_LIMIT:
            return {"raw": "none", "confidence": 0.0, "candidate": "none",
                    "pinch_dist": None, "probs": {}, "reason": "glitch"}

        proba = self.model.predict_proba(pd.DataFrame([vec], columns=self.columns))[0]
        i = int(np.argmax(proba))
        raw, conf = self.classes[i], float(proba[i])
        pd_ = self._pinch_dist(vec)

        candidate, reason = raw, ""
        if conf < CONF.get(raw, DEFAULT_CONF):
            candidate, reason = "none", "low_conf"
        elif raw == "pinch" and pd_ >= PINCH_T:
            candidate, reason = "none", "pinch_dist"

        return {"raw": raw, "confidence": conf, "candidate": candidate, "pinch_dist": pd_,
                "probs": {c: round(float(p), 3) for c, p in zip(self.classes, proba)},
                "reason": reason}

    def _pinch_dist(self, vec):
        s = self.stride
        return float(np.hypot(vec[4 * s] - vec[8 * s], vec[4 * s + 1] - vec[8 * s + 1]))

    def update(self, hand, w, h):
        """hand: list of 21 landmarks or None. Returns a dict describing this frame."""
        now = time.time()
        out = {"raw": "none", "confidence": 0.0, "candidate": "none", "pinch_dist": None,
               "streak": 0, "event": None, "hand": hand is not None,"reason":""}

        if hand is None:                    # hand lost: forget everything in progress
            self.stab.reset()
            # self.swipe.reset()    has a window size for swipe detector we dont want to lose fromaes
            return out

        vec = normalize_landmarks(hand, w, h, use_z=self.use_z)
        if np.abs(vec).max() > GLITCH_LIMIT:            # broken frame, ignore
            self.stab.update("none", now)
            return out

        proba = self.model.predict_proba(pd.DataFrame([vec], columns=self.columns))[0]
        i = int(np.argmax(proba))
        raw, conf = self.classes[i], float(proba[i])
        pd_ = self._pinch_dist(vec)
        out.update(raw=raw, confidence=conf, pinch_dist=pd_)

        # ---- filters: confidence, then the pinch geometry rule ----
        candidate = raw
        reason = ""
        if raw != "none":
            if conf < CONF.get(raw, DEFAULT_CONF):
                reason = "low_conf"
            elif raw == "pinch" and pd_ >= PINCH_T:
                reason = "pinch_dist"
        out["reason"] = reason
        if conf < CONF.get(raw, DEFAULT_CONF):
            candidate = "none"
        if raw == "pinch" and pd_ >= PINCH_T:
            candidate = "none"
        out["candidate"] = candidate

        # ---- swipe (motion) takes priority over static gestures ----
        if self.swipe.update(hand[0].x, now):
            self.stab.reset()
            self.lock_until = now + 1.0
            out["event"] = "swipe_left"
            out["reason"]="moving"
            return out

        if now < self.lock_until or self.swipe.moving_fast(now):
            self.stab.update("none", now)               # hand is moving: no static gestures
        else:
            out["event"] = self.stab.update(candidate, now)

        out["streak"] = self.stab.count if self.stab.cand == candidate else 0
        return out
