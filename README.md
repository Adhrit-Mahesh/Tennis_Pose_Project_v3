# Computer Vision Coaching System For Tennis

An on-demand tennis coach. Film your swings, and it tells you the one thing to work on, why it matters, and how to practice it.

## Why this exists

Getting better at tennis usually means finding a skilled partner or booking time with a coach. Neither is available at 11pm when you finally have a free hour, or at 6am before work or school. This project exists to close that gap: point a camera at yourself, swing, and get feedback grounded in biomechanics, whenever you actually have the time to train.

## Use it

    python src/analyze.py path/to/video.mp4 --hand right --player yourname

`--player` is optional. With it, the coach remembers what you worked on last time.
Film your whole body, start a couple of seconds before you swing, and get 5 or more swings.

As a web server: `uvicorn app.api:app --reload`, then open http://127.0.0.1:8000/docs

## How it works

    video -> 3D body points (MediaPipe) -> find each swing -> which shot
          -> measure it (knee bend, hip turn, ...) -> compare to pros -> coach

| File in `src/` | What it does |
|---|---|
| `pose.py` | Reads the video and gets 13 body points in 3D |
| `features.py` | Flips lefties, finds swings, evens out video speed, faces every player the same way |
| `train.py`, `predict.py` | Train the shot model, or just name the shots in a video |
| `measure.py` | Turns a swing into numbers a coach cares about |
| `build_ranges.py` | Learns the normal ranges from pro swings |
| `coach.py` | Finds the likely root problem and says it like a coach |
| `analyze.py` | Runs all of it |
| `wearable_sync.py` | Lines up the wearable with the video (only tested on fake data) |

`hip.py` reads the hip sensor and finds every hip turn: `python src/hip.py H001.CSV`

`wearable/` has the hip sensor's Arduino code (PlatformIO, open that folder by itself). The earlier wrist version is in `wearable/old_wrist_version/`.
The hip sensor has only been tested in simulation so far.

## How well it works

Tested on clips and players it did not train on:

- **Shot type:** 98% on whole pro swings (184), 91% on THETIS players (220 swings, indoors, no ball)
- **Coaching:** tells 23% of pro forehands, 21% of backhands and 14% of serves that something is off. The old rules flagged 100% of pro forehands
- Backhand coaching barely separates beginners from experts, so trust it least

**Not tested yet:** phone video of regular players on a real court.

**What one camera can't do:** tell which body part fires first. We tested it, and even pros came out as a coin flip.
Which problem gets called the "root" is a coaching rule (legs, then hips, then arm), not something the data proved.

## Data

- `pro_full_pose.npz`: 184 whole pro swings, one per clip
- `pro_pose.npz`: 308 older cuts, many only part of a swing. Extra training only
- `thetis_pose.npz`, `thetis_take2_pose.npz`: 55 players filmed twice, from the [THETIS dataset](https://github.com/THETIS-dataset/dataset)

Camera angle and hitting hand are saved inside these files. The original videos and label sheets are kept with the old version, not in this repo.

Test scores are in `results/cross_validation.json`.

## Stack

Python 3.11, MediaPipe, OpenCV, scikit-learn, NumPy, SciPy, FastAPI, PlatformIO
