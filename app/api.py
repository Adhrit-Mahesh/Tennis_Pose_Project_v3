"""
api.py
The web server. An app or website talks to this to use the coach.

Run it from the project folder:  uvicorn app.api:app --reload

Endpoints:
  POST /analyze               upload a video, get coaching back
  GET  /session/{session_id}  get the results of an older upload
  GET  /health                just says ok, to check the server is running
"""
import json
import re
import shutil
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))   # the files in src/ import each other by name

from analyze import analyze_video  # noqa: E402

app = FastAPI(title="Tennis AI Coach", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # lets any website call this. lock it down before going public
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS = ROOT / "data" / "sessions"


@app.post("/analyze")
def analyze(file: UploadFile = File(...), hand: str = "right", player: str | None = None):
    """
    Upload a tennis video and get coaching.

    - **file**: video file (.mp4, .mov, .avi, .mkv)
    - **hand**: the player's hitting hand ("right" or "left")
    - **player**: optional name, so the coach remembers what they worked on last time
    """
    # plain def (not async) so FastAPI runs the slow analysis in a
    # background thread instead of freezing the whole server
    if hand not in ("right", "left"):
        raise HTTPException(400, "hand must be 'right' or 'left'")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    session_id = uuid.uuid4().hex[:8]
    folder = SESSIONS / session_id
    folder.mkdir(parents=True)
    video = folder / f"video{suffix}"
    with open(video, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = {"session_id": session_id, **analyze_video(str(video), hand, player)}
    except ValueError as e:   # something the player can fix, like nobody in the video
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")
    (folder / "analysis.json").write_text(json.dumps(result, indent=2))
    return result


@app.get("/session/{session_id}")
def get_session(session_id: str):
    """Get the saved results from an older upload."""
    path = SESSIONS / session_id / "analysis.json"
    if not re.fullmatch(r"[0-9a-f]{8}", session_id) or not path.exists():
        raise HTTPException(404, f"Session '{session_id}' not found.")
    return json.loads(path.read_text())


@app.get("/health")
def health():
    return {"status": "ok"}
