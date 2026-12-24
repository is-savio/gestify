import json
import os
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

import requests
from dotenv import load_dotenv

load_dotenv()
CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")
REDIRECT_URI = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8000/callback")
SCOPES = ("user-read-playback-state user-modify-playback-state "
          "user-read-currently-playing user-library-modify")
AUTH_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"
API = "https://api.spotify.com/v1"
TOKEN_FILE = Path(__file__).parent / "tokens.json"


class SpotifyError(Exception):
    """A problem we can show to the user as a message."""


class Spotify:
    def __init__(self):
        self._lock = threading.RLock()
        self._tokens = json.loads(TOKEN_FILE.read_text()) if TOKEN_FILE.exists() else None
        self._oauth_state = None
        self._prev_volume = None
        self._np_cache = (0.0, None)           # (time, value)

    # ---------- OAuth ----------
    @property
    def logged_in(self):
        return self._tokens is not None

    def login_url(self):
        if not CLIENT_ID:
            raise SpotifyError("SPOTIFY_CLIENT_ID missing in .env")
        self._oauth_state = secrets.token_urlsafe(16)
        q = urlencode({"client_id": CLIENT_ID, "response_type": "code",
                       "redirect_uri": REDIRECT_URI, "scope": SCOPES,
                       "state": self._oauth_state})
        return f"{AUTH_URL}?{q}"

    def handle_callback(self, code, state):
        if not state or state != self._oauth_state:
            raise SpotifyError("OAuth state mismatch (possible forged request)")
        self._token_request({"grant_type": "authorization_code",
                             "code": code, "redirect_uri": REDIRECT_URI})

    def _token_request(self, data):
        r = requests.post(TOKEN_URL, data=data, auth=(CLIENT_ID, CLIENT_SECRET), timeout=10)
        if r.status_code != 200:
            raise SpotifyError(f"Token request failed: {r.status_code} {r.text[:120]}")
        tok = r.json()
        with self._lock:
            old_refresh = self._tokens.get("refresh_token") if self._tokens else None
            self._tokens = {
                "access_token": tok["access_token"],
                # a refresh response may omit a new refresh_token: keep the old one
                "refresh_token": tok.get("refresh_token", old_refresh),
                "expires_at": time.time() + tok["expires_in"] - 30,   # 30 s safety margin
            }
            TOKEN_FILE.write_text(json.dumps(self._tokens))

    def _access_token(self):
        with self._lock:
            if not self._tokens:
                raise SpotifyError("Not logged in to Spotify")
            if time.time() >= self._tokens["expires_at"]:
                self._token_request({"grant_type": "refresh_token",
                                     "refresh_token": self._tokens["refresh_token"]})
            return self._tokens["access_token"]

    # ---------- low-level call ----------
    def _call(self, method, path, **kw):
        r = requests.request(method, API + path, timeout=10,
                             headers={"Authorization": f"Bearer {self._access_token()}"}, **kw)
        if r.status_code == 404:
            raise SpotifyError("No active device: open Spotify and press play once")
        if r.status_code == 403:
            raise SpotifyError("Forbidden: Premium required, missing scope, or not allowed on this device")
        if r.status_code == 429:
            raise SpotifyError(f"Rate limited, retry in {r.headers.get('Retry-After', '?')} s")
        if r.status_code == 401:
            raise SpotifyError("Token rejected: log in again")
        if r.status_code >= 400:
            raise SpotifyError(f"Spotify error {r.status_code}: {r.text[:120]}")
        self._np_cache = (0.0, None)           # anything we did may change what's playing
        return r

    def _playback(self):
        r = self._call("GET", "/me/player")
        return None if r.status_code == 204 else r.json()

    # ---------- now playing (cached 2 s so polling can't hit rate limits) ----------
    def now_playing(self):
        if not self.logged_in:
            return {"logged_in": False}
        t, val = self._np_cache
        if val is not None and time.time() - t < 2:
            return val
        try:
            st = self._playback()
        except SpotifyError as e:
            return {"logged_in": True, "error": str(e)}
        if not st or not st.get("item"):
            val = {"logged_in": True, "is_playing": False, "title": None}
        else:
            it = st["item"]
            imgs = (it.get("album") or {}).get("images") or []
            val = {"logged_in": True, "is_playing": st["is_playing"], "title": it["name"],
                   "artists": ", ".join(a["name"] for a in it.get("artists", [])),
                   "album": (it.get("album") or {}).get("name"),
                   "image": imgs[-1]["url"] if imgs else None,      # smallest image
                   "volume": (st.get("device") or {}).get("volume_percent"),
                   "device": (st.get("device") or {}).get("name")}
        self._np_cache = (time.time(), val)
        return val

    # ---------- actions ----------
    def play_pause(self):
        st = self._playback()
        if st is None:
            raise SpotifyError("No active device: open Spotify and press play once")
        if st["is_playing"]:
            self._call("PUT", "/me/player/pause")
            return "Paused"
        self._call("PUT", "/me/player/play")
        return "Playing"

    def next(self):
        self._call("POST", "/me/player/next")
        return "Next track"

    def previous(self):
        self._call("POST", "/me/player/previous")
        return "Previous track"

    def like(self):
        st = self._playback()
        item = st.get("item") if st else None
        if not item or item.get("type") != "track":
            raise SpotifyError("Nothing to like: no track is playing")
        self._call("PUT", "/me/library", params={"uris": item["uri"]})
        return f"Liked: {item['name']}"

    def mute_toggle(self):
        st = self._playback()
        dev = st.get("device") if st else None
        vol = dev.get("volume_percent") if dev else None
        if vol is None:
            raise SpotifyError("This device doesn't support volume control")
        if vol > 0:
            self._prev_volume = vol
            self._call("PUT", "/me/player/volume", params={"volume_percent": 0})
            return "Muted"
        restore = self._prev_volume or 50
        self._call("PUT", "/me/player/volume", params={"volume_percent": restore})
        return f"Unmuted ({restore}%)"