# Gestify: control Spotify with hand gestures

Real-time hand-gesture recognition from a webcam, used to control Spotify playback.
MediaPipe extracts 21 hand landmarks, a scikit-learn classifier trained on a self-collected dataset
recognises static gestures, a motion rule detects swipes, and a FastAPI backend maps stable gestures
to Spotify Web API calls. A small web page shows the live video, the recognised gesture and the
current track.

## Gesture map

| Gesture | How it is detected | Spotify action |
|---|---|---|
| Open palm | ML classifier | Play / pause |
| Thumbs up | ML classifier | Like the current song (save to library) |
| Two fingers | ML classifier | Next track |
| Swipe left | Motion rule on the wrist position (not ML) | Previous track |
| Pinch | ML classifier **and** a geometry rule (thumb-tip to index-tip distance) | Mute / unmute (volume 0 / restore) |

## How it works

```
Webcam (OpenCV, backend)
   -> MediaPipe HandLandmarker -> 21 landmarks (x, y, z)
        |-- normalise (wrist = origin, scale = wrist->middle-knuckle) -> Random Forest
        |        -> confidence filter + pinch geometry rule -> candidate gesture
        |        -> sliding-window vote (7 of last 10) + fire-once + cooldown -> EVENT
        '-- raw wrist x over the last 0.5 s -> swipe detector -> EVENT
   EVENT -> executor thread -> Spotify Web API (play/pause, like, next, previous, volume)

FastAPI serves: the MJPEG video stream, /state, /predict, /control, Spotify login and the web page.
Browser: displays video, gesture, track; buttons call /control.
```

## Project structure

```
gestify/
├── app/                      backend (run with: uvicorn app.main:app)
│   ├── main.py               FastAPI routes: /predict /control /state /video /camera/* /login /callback
│   ├── gesture_engine.py     classifier wrapper, filters, Stabilizer (voting), SwipeDetector
│   ├── camera_worker.py      background camera thread, shares frame + state through a lock
│   ├── hand_tracker.py       MediaPipe HandLandmarker wrapper + read_frame()
│   ├── features.py           landmark normalisation (the feature vector)
│   ├── spotify_client.py     OAuth (Authorization Code flow), token refresh, player calls
│   ├── config.py             all file paths
│   └── static/index.html     frontend
├── ml/                       dataset + training (run with: python -m ml.<name>)
│   ├── collect_data.py       record labelled landmark samples to data/dataset.csv
│   ├── train.py              compare models, show confusion matrix, save the final model
│   ├── inspect_dataset.py    sanity checks on the dataset
│   └── pinch_analysis.py     pinch-distance statistics per class
├── tools/
│   └── live_demo.py          run the recogniser in an OpenCV window, without the server
├── scripts/
│   └── download_hand_model.py
├── data/dataset.csv          collected dataset
├── models/                   gesture_model.joblib (+ hand_landmarker.task after download)
├── .env.example  .gitignore  requirements.txt  README.md
```

## Requirements

- Python version supported by MediaPipe (check the install page if `pip install mediapipe` fails)
- A webcam
- A Spotify **Premium** account (playback control needs it, and Spotify requires the app owner of a
  development/Personal-tier app to have Premium)
- The Spotify app open on some device with something played once (the API needs an *active device*)

## Setup

```bash
git clone <your-repo-url> && cd gestify
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
python -m pip install -r requirements.txt
python scripts/download_hand_model.py
```

### Spotify credentials

1. Create an app in the Spotify for Developers dashboard, tick **Web API**.
2. Add the Redirect URI `http://127.0.0.1:8000/callback` (exactly; use `127.0.0.1`, not `localhost`).
3. Copy `.env.example` to `.env` and fill in the client ID and secret.

## Run

Always run from the project root, with the venv active.

```bash
uvicorn app.main:app
```

Open `http://127.0.0.1:8000/`, then:

1. Click **Connect Spotify** and approve the permissions (needed once; tokens are stored in `tokens.json`).
2. Start Spotify on any device and play a song once.
3. Click **Start camera**. The camera is off until you press this, and off again when you press Stop.
4. Hold a gesture for about a quarter of a second. Each gesture fires once per hold.

Interactive API docs: `http://127.0.0.1:8000/docs`

## Train your own model

```bash
python -m ml.collect_data --session s1     # keys 1-5 pick a label, SPACE starts/stops recording, q quits
python -m ml.inspect_dataset               # check class balance per session
python -m ml.train                         # compare RandomForest / SVM / MLP, with and without z
python -m ml.train --detail RandomForest --use_z --test_session s3   # confusion matrix
python -m ml.train --save RandomForest --use_z                       # writes models/gesture_model.joblib
```

Record at least three sessions at different times, lighting and distances. Tests are done by holding
out a whole session, because neighbouring frames are near-duplicates and a random split would leak.

## API

| Endpoint | Method | Purpose |
|---|---|---|
| `/predict` | POST | `{landmarks:[21 x {x,y,z}], width, height}` -> `{gesture, confidence, metadata}` (single frame, no smoothing) |
| `/control` | POST | `{gesture, action}` -> `{status, message, current_track}`. Either field may be used; actions: `play_pause`, `like`, `next`, `previous`, `mute_toggle` |
| `/state` | GET | Latest per-frame result, last event, last Spotify action, camera running flag |
| `/video` | GET | MJPEG stream of the annotated camera feed |
| `/camera/start`, `/camera/stop` | POST | Turn the camera loop on or off |
| `/login`, `/callback` | GET | Spotify OAuth |
| `/now-playing` | GET | Current track info |

## Results

Leave-one-session-out accuracy on sessions s1-s3 (train on two sessions, test on the third; mean of 3):

| Model | Without z | With z |
|---|---|---|
| Random Forest | 0.917 | 0.924 |
| SVM (RBF) | 0.914 | 0.915 |
| MLP (64,32) | 0.908 | 0.909 |

The final model is a Random Forest with z (63 features), trained on all sessions. Most errors are between
`pinch` and `none` (relaxed hands that resemble a partial pinch); a geometry rule on the thumb-index
distance (threshold 0.28 palm-lengths) removes most false pinches.

## Limitations

- One user, one hand, one camera setup. A different camera or a mirrored feed changes the features
  (collect data with the same setup you will run with).
- Swipe direction depends on the camera mirroring (`SWIPE_SIGN` in `gesture_engine.py`).
- Needs Spotify Premium and an active device. Mute needs a device that allows remote volume control.
- Per-frame accuracy is about 90-93%; reliability comes from the voting window, not from the classifier alone.
- The pinch rule uses 2D distance, which weakens when the hand points straight at the camera.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named cv2` | The venv is not active, or the wrong interpreter is selected in the editor |
| `Unable to open file ... hand_landmarker.task` | Run `python scripts/download_hand_model.py` |
| `ERR_CONNECTION_REFUSED` | The server is not running or crashed on startup; read the terminal |
| Spotify `INVALID_CLIENT: Invalid redirect URI` | Dashboard URI and `.env` differ; use `127.0.0.1` |
| "No active device" | Open Spotify and press play once |
| 403 from Spotify | Not Premium, or a scope was added after login: delete `tokens.json` and log in again |

## Tech stack

Python, OpenCV, MediaPipe (Tasks API), NumPy, pandas, scikit-learn, joblib, FastAPI, Uvicorn, Pydantic,
requests, python-dotenv, plain HTML/CSS/JavaScript, Spotify Web API.