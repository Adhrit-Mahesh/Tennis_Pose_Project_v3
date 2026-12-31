# Tennis Video Analyzer

An on-demand tennis coach. Film your swings, and it tells you the one thing to work on, why it matters, and how to practice it.

## Why this exists

Getting better at tennis usually means finding a skilled partner or booking time with a coach. Neither is available at 11pm when you finally have a free hour, or at 6am before work or school. This project exists to close that gap: point a camera at yourself, swing, and get feedback grounded in biomechanics, whenever you actually have the time to train.

## Set it up

You need Python 3.11. In the project folder:

    python -m venv venv
    venv\Scripts\activate            (Windows)
    source venv/bin/activate         (Mac or Linux)
    python -m pip install -r requirements.txt

## Use it

    python src/analyze.py path/to/video.mp4 --hand right --player yourname

`--player` is optional. With it, the coach remembers what you worked on last time.
Film from the front with your whole body in the frame, start a couple of seconds before you swing, and get 5 or more swings.

Or use the web page:

    python -m uvicorn app.api:app

Then open http://127.0.0.1:8000

The web page deletes your video as soon as the coaching is done and only keeps the results. Your history is saved for your name on that one browser, so it won't mix with someone else who has the same name.

The hip sensor is a working prototype. It isn't connected to the coaching yet:

    python src/hip.py H001.CSV                                       how fast and how far your hips turned
    python src/wearable_sync.py video.mp4 H001.CSV --hand right      line it up with a video

## How it's organized

| Folder | What's in it |
|---|---|
| `frontend/` | The web page: `index.html` (what's on it), `style.css` (how it looks), `app.js` (what the buttons do) |
| `app/` | The back end: `api.py` takes a video from the page, runs the coach, sends the results back |
| `src/` | The coach itself. All the tennis math is here |
| `wearable/` | The hip sensor's Arduino code |
| `models/`, `data/`, `results/` | The trained model, what it learned from, and its test scores |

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
| `feet.py` | Checks if your feet moved, if you jumped, and if you lost your balance |
| `coach.py` | Finds the likely root problem and says it like a coach |
| `analyze.py` | Runs all of it |
| `hip.py` | Reads the hip sensor and finds every hip turn |
| `wearable_sync.py` | Lines up the hip sensor with a video, to see if your hips or arm went first (only tested on fake data) |

`wearable/` has the hip sensor's Arduino code (PlatformIO, open that folder by itself). The earlier wrist version is in `wearable/old_wrist_version/`.

## How well it works

Tested on clips and players it did not train on:

- **Shot type:** 98% on whole pro swings (184), 91% on THETIS players (220 swings, indoors, no ball)
- **Finding swings:** 98% in slow-mo and 86% at normal speed, with a short pause between swings (joined-up THETIS clips, 8 swings each)
- **Coaching:** how often it finds something to fix when it only gets one swing. Better players should get flagged less, and they do:

| | Pros | THETIS experts | THETIS beginners |
|---|---|---|---|
| Forehand | 25% | 63% | 81% |
| Backhand | 22% | 19% | 45% |
| Serve | 13% | 33% | 60% |

- That's 184 pro clips and 440 THETIS swings. Each pro clip was judged against ranges made without it, but the same pro can be in more than one clip
- The whole-video feedback (5 or more swings) hasn't been scored like this yet, because THETIS only has 2 to 4 swings of a shot per player, and the pro clips aren't labeled by player
- Every check is compared to what pros do, not to made-up numbers. THETIS shows how noisy each one is, and whether it tells beginners from experts

**Hip sensor:** it recorded a real 59 second session with nothing missed, and found 14 forehand turns from 192 to 501 degrees per second.
Lining it up with a video has only been tested on made-up data. Nobody has checked yet that it can tell good hips from bad.

**On real phone video** (one player, 13 slow-mo clips on an indoor court, none used for training):

- **Filmed from the front:** found 75 of 76 swings, and named 74 of those right. It was not sure about the other one, so it skipped it
- **Filmed from behind:** it still finds and names most swings, but the coaching wasn't reliable, so it asks for a front view instead
- **Coaching:** the player made mistakes on purpose, then said which swings they were. It caught the serve with no jump, all 3 bad forehands (plus one more), and the free arm that wasn't coming back. A footwork check added after that also caught the still feet on 2 of the 3 bad backhands (it never found the third swing), the hop on one serve, and another serve with no jump that wasn't on the list. Some rules were tuned on these same clips, so they still need a test on other people

**The overall list** judges the whole video together. With 5 or more swings of a shot it always tells you the biggest differences from the pros, and says if one is small enough that you're still in their range.

**Footwork** (`src/feet.py`) only compares your swings to each other, not to pros, because the camera moves in the pro videos. It needs 5 or more swings of the same shot, your feet in the picture, and a phone that's sitting still. If your feet never move on any swing, it won't notice.

**What it can't judge:** the toss, grip, racket face, or where the ball goes.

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

## Credits

**THETIS dataset.** The beginner and expert swings come from [THETIS](https://github.com/THETIS-dataset/dataset). Its authors ask anyone who uses it to cite this paper:

> Gourgari, S., Goudelis, G., Karpouzis, K., & Kollias, S. (2013). THETIS: Three dimensional tennis shots a human action dataset. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition Workshops* (pp. 676-681). [Read it here](https://openaccess.thecvf.com/content_cvpr_workshops_2013/W08/papers/Gourgari_THETIS_Three_Dimensional_2013_CVPR_paper.pdf)

**Pro swings.** Measured from slow-motion videos by Love Tennis: [forehands](https://www.youtube.com/watch?v=lgCokC--lyI), [backhands](https://www.youtube.com/watch?v=wFwidKBUt9M) and [serves](https://www.youtube.com/watch?v=A-Hcgjz1uow). None of their footage is in this repo.

Neither one is part of this project or has endorsed it.
