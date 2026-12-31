"""
api.py
The back end. It takes a video, runs the coach on it, and sends back the results.
It also hands out the web page in frontend/, which is what people actually see.

Run it from the project folder:  python -m uvicorn app.api:app
Then open http://127.0.0.1:8000

Endpoints:
  GET  /                      the web page
  POST /analyze               upload a video, get coaching back
  GET  /session/{session_id}  get the results of an older upload
  GET  /health                just says ok, to check the server is running
"""
import json
import re
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))   # the files in src/ import each other by name

from analyze import analyze_video  # noqa: E402

app = FastAPI(title="Tennis Video Analyzer", version="3.0.0")

SESSIONS = ROOT / "data" / "sessions"


@app.post("/analyze")
def analyze(file: UploadFile = File(...), hand: str = Form("right"),
            player: str | None = Form(None), device: str | None = Form(None)):
    """
    Upload a tennis video and get coaching.

    - **file**: video file (.mp4, .mov, .avi, .mkv)
    - **hand**: the player's hitting hand ("right" or "left")
    - **player**: optional name, so the coach remembers what they worked on last time
    - **device**: the random ID the web page makes for each browser. History is saved per name and device,
      so two people named Alex don't share one. Without it, nothing is remembered

    The video is deleted as soon as the coaching is done. Only the results are kept.
    """
    # plain def (not async) so FastAPI runs the slow analysis in a
    # background thread instead of freezing the whole server
    if hand not in ("right", "left"):
        raise HTTPException(400, "hand must be 'right' or 'left'")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    if device and not re.fullmatch(r"[0-9a-f]{32}", device):
        raise HTTPException(400, "device isn't a valid ID")
    who = f"{player}-{device}" if player and device else None

    session_id = uuid.uuid4().hex[:8]
    try:
        # the video only lives in this temporary folder, which gets deleted no matter what happens
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            video = Path(temp) / f"video{suffix}"
            with open(video, "wb") as f:
                shutil.copyfileobj(file.file, f)
            result = {"session_id": session_id, **analyze_video(str(video), hand, who)}
    except ValueError as e:   # something the player can fix, like nobody in the video
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {e}")
    folder = SESSIONS / session_id
    folder.mkdir(parents=True)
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


# Everything else is the web page. This has to stay last, or it would block the endpoints above
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
