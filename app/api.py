"""
api.py
The web server. An app or website talks to this to use the analyzer.

Run it with:  uvicorn app.api:app --reload

Endpoints:
  POST /analyze               upload a video, get feedback back
  GET  /session/{session_id}  get the results of an older upload
  GET  /health                just says ok, to check the server is running
"""
import uuid
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.pipeline import analyze_video

app = FastAPI(title="Tennis AI Coach", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # lets any website call this. lock it down before going public
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("data/raw_videos")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.post("/analyze")
def analyze(
    file: UploadFile = File(...),
    hand: str = "right",
):
    """
    Upload a tennis video and receive coaching feedback.

    - **file**: Video file (.mp4, .mov, .avi, .mkv)
    - **hand**: Dominant hand of the player ("right" or "left")
    """
    # plain def (not async) so FastAPI runs the slow analysis in a
    # background thread instead of freezing the whole server
    if hand not in ("right", "left"):
        raise HTTPException(400, "hand must be 'right' or 'left'")

    allowed = {".mp4", ".mov", ".avi", ".mkv"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(400, f"Unsupported file type: {suffix}")

    session_id = str(uuid.uuid4())[:8]
    video_path = UPLOAD_DIR / f"{session_id}{suffix}"

    # save the uploaded video
    with open(video_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = analyze_video(
            video_path=str(video_path),
            session_id=session_id,
            hand=hand,
        )
    except Exception as e:
        raise HTTPException(500, f"Analysis failed: {str(e)}")

    return result


@app.get("/session/{session_id}")
def get_session(session_id: str):
    """Get the saved results from an older upload."""
    import json
    result_path = Path("data/user_sessions") / session_id / "analysis.json"
    if not result_path.exists():
        raise HTTPException(404, f"Session '{session_id}' not found.")
    with open(result_path) as f:
        return json.load(f)


@app.get("/health")
def health():
    return {"status": "ok"}
