import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.camera_worker import CameraWorker
from app.config import STATIC_DIR
from app.gesture_engine import GestureEngine
from app.spotify_client import Spotify, SpotifyError

engine = GestureEngine()
spotify = Spotify()
executor = ThreadPoolExecutor(max_workers=1)      # one worker = Spotify calls run in order

GESTURE_ACTIONS = {
    "open_palm": "play_pause",
    "thumbs_up": "like",
    "two_fingers": "next",
    "swipe_left": "previous",
    "pinch": "mute_toggle",
}
ACTIONS = {
    "play_pause": spotify.play_pause, "like": spotify.like, "next": spotify.next,
    "previous": spotify.previous, "mute_toggle": spotify.mute_toggle,
}


def run_gesture(gesture):
    action = GESTURE_ACTIONS.get(gesture)
    try:
        msg = ACTIONS[action]() if action else f"no action mapped for {gesture}"
    except SpotifyError as e:
        msg = f"ERROR: {e}"
    except Exception as e:                         # never let the worker die silently
        msg = f"ERROR: {type(e).__name__}: {e}"
    worker.note_action(f"{gesture} -> {action}: {msg}")


worker = CameraWorker(engine, on_event=lambda g: executor.submit(run_gesture, g))


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield                                          # camera stays OFF at startup
    worker.stop()
    executor.shutdown(wait=False)


app = FastAPI(title="Gestify", lifespan=lifespan)


# ---------- schemas ----------
class Point(BaseModel):
    x: float
    y: float
    z: float = 0.0


class PredictRequest(BaseModel):
    landmarks: list[Point] = Field(min_length=21, max_length=21)
    width: int = Field(640, gt=0)
    height: int = Field(480, gt=0)


class ControlRequest(BaseModel):
    gesture: str = ""
    action: str = ""


# ---------- required endpoints ----------
@app.post("/predict")
def predict(req: PredictRequest):
    r = engine.classify(req.landmarks, req.width, req.height)
    return {
        "gesture": r["candidate"],
        "confidence": round(r["confidence"], 3),
        "metadata": {
            "raw_label": r["raw"],
            "rejected_because": r["reason"] or None,
            "pinch_dist": None if r["pinch_dist"] is None else round(r["pinch_dist"], 3),
            "probabilities": r["probs"],
            "uses_z": engine.use_z,
        },
    }


@app.post("/control")
def control(req: ControlRequest):
    action = req.action or GESTURE_ACTIONS.get(req.gesture)
    if action not in ACTIONS:
        raise HTTPException(400, f"Unknown action/gesture. Actions: {list(ACTIONS)}")
    try:
        message, status = ACTIONS[action](), "ok"
    except SpotifyError as e:
        message, status = str(e), "error"
    return {"status": status, "message": message, "current_track": spotify.now_playing()}


# ---------- camera ----------
@app.post("/camera/start")
def camera_start():
    worker.start()
    return {"running": worker.is_running()}


@app.post("/camera/stop")
def camera_stop():
    worker.stop()
    return {"running": worker.is_running()}


@app.get("/state")
def state():
    return {**worker.get_state(), "running": worker.is_running()}


def _mjpeg():
    while worker.is_running():                     # ends when the camera is stopped
        jpeg = worker.get_jpeg()
        if jpeg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        time.sleep(0.03)


@app.get("/video")
def video():
    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---------- Spotify auth + info ----------
@app.get("/login")
def login():
    try:
        return RedirectResponse(spotify.login_url())
    except SpotifyError as e:
        raise HTTPException(500, str(e))


@app.get("/callback")
def callback(code: str = "", state: str = "", error: str = ""):
    if error or not code:
        raise HTTPException(400, f"Spotify login failed: {error or 'no code'}")
    try:
        spotify.handle_callback(code, state)
    except SpotifyError as e:
        raise HTTPException(400, str(e))
    return RedirectResponse("/")


@app.get("/now-playing")
def now_playing():
    return spotify.now_playing()


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")