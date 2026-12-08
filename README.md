# Computer Vision Coaching System For Tennis

An on-demand tennis coaching tool that analyzes swing form from video and gives actionable feedback without a hitting partner. 

## Why this exists

Getting better at tennis usually means finding a skilled partner or booking time with a coach. Neither is available at 11pm when you finally have a free hour, or at 6am before work or school. This project exists to close that gap: point a camera at yourself, swing, and get feedback grounded in biomechanics, whenever you actually have the time to train.

## What it does

- **Analyzes swing video** frame-by-frame using pose estimation, tracking 13 key body landmarks through the full motion
- **Classifies shot type** as forehand, backhand, or serve using a trained classifier (~82% 5-fold cross-validated accuracy across 406 labeled swings)
- **Detects form errors** through a rule-based biomechanics engine built on real coaching principles (elbow angle, weight transfer, follow-through, etc.)
- **Delivers tiered feedback**  the fewer errors detected, the more advanced the coaching resources it recommends, so beginners and advanced players get fundamentally different guidance from the same system

## How it works

The pipeline is built to be modular so each stage can be tested, tuned, and improved independently, which matters a lot given how much the model layer changed during development (see below).

    Raw video -> Frame extraction -> Pose estimation (MediaPipe)
        -> Feature engineering (joint angles, velocities, distances)
        -> Shot classification (RandomForest)
        -> Biomechanics analysis (rule-based error detection)
        -> Tiered feedback generation

This describes the current process to arrive at the feedback and what additions were used. 

## Stack

- **Python 3.11**
- **MediaPipe** - pose estimation
- **OpenCV** - video/frame processing
- **scikit-learn** - shot classification (RandomForest)
- **NumPy / SciPy** - feature computation
- **FastAPI** - backend API layer
- **Jupyter** - data exploration and model training notebooks

## Design Change

The original plan called for a TensorFlow-based classifier. In practice, TensorFlow introduced version conflicts with the rest of the computer vision stack that weren't worth fighting. Switching to scikit-learn's RandomForest turned a fragile environment into a stable one.

The first model reported 91% on a single train/test split. That number turned out to come from a bug: the training data had empty loading and contact phases, so the model trained on different data than it saw in real use (where it only got ~70%). After fixing it and using 5-fold cross validation, the honest number is ~82%.

## Current status

- Full pipeline built and functional end-to-end
- Shot classifier trained (~82% cross-validated)
- Left-handed players supported (swings are mirrored)
- Rule-based biomechanics + tiered feedback engine implemented
- Data generation pipeline: auto-detects individual swings from long video and extracts labeled training samples
- Personal footage testing — in progress
- User-facing interface — not yet built

## What's next

- Testing against real personal swing footage (not just ATP reference clips)
- Building an actual interface so this stops being something only I can run from a terminal
- Expanding the feedback library as more error patterns get identified

---

*This project is actively being developed. The goal is a tool you can actually train with, not just a demo.*