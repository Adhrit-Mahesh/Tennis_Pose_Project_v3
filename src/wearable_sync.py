"""
wearable_sync.py
Lines up data from the wrist wearable (Arduino + MPU-6050) with the video,
so each swing gets both the camera view (form) and the IMU numbers (speed).

This is a first try. It has only been tested on fake data, not a real session yet.

How it works:
  1. load the wearable CSV
  2. turn the gyro readings into one "how fast is the wrist spinning" number
  3. the video already has wrist speed for every frame
  4. slide the two signals past each other until they line up best
     (cross-correlation). the best slide amount = the time offset
  5. for each swing in the video, grab the IMU peak from the same moment

Expected CSV columns (change WEARABLE_COLUMNS if the Arduino logs different names):
  time_ms, ax, ay, az, gx, gy, gz
  accel in g, gyro in degrees per second (MPU-6050 defaults)
"""
import csv
import numpy as np

WEARABLE_COLUMNS = {
    "time": "time_ms",
    "ax": "ax", "ay": "ay", "az": "az",
    "gx": "gx", "gy": "gy", "gz": "gz",
}

# MPU-6050 max gyro range is +-2000 deg/s. a hard serve can go past this,
# so readings stuck at the max mean the sensor topped out
GYRO_LIMIT_DPS = 2000

# rough distance from wrist to the middle of the racket strings, in meters
# (used to turn wrist spin into an estimated racket speed)
WRIST_TO_SWEETSPOT_M = 0.55


def load_wearable_csv(path: str) -> dict:
    """
    Read the wearable's CSV log.

    Returns:
        {"t": seconds from the start, "acc": Nx3 in g, "gyro": Nx3 in deg/s}
    """
    c = WEARABLE_COLUMNS
    t, acc, gyro = [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                t.append(float(row[c["time"]]) / 1000.0)
                acc.append([float(row[c["ax"]]), float(row[c["ay"]]), float(row[c["az"]])])
                gyro.append([float(row[c["gx"]]), float(row[c["gy"]]), float(row[c["gz"]])])
            except (KeyError, ValueError):
                continue  # skip broken lines (SD card writes sometimes get cut off)
    t = np.array(t)
    return {"t": t - t[0], "acc": np.array(acc), "gyro": np.array(gyro)}


def spin_speed(gyro: np.ndarray) -> np.ndarray:
    """Total wrist spin speed in deg/s, no matter which direction it's spinning."""
    return np.linalg.norm(gyro, axis=1)


def _resample(t: np.ndarray, x: np.ndarray, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Put a signal on an even time grid so two signals can be compared sample by sample."""
    grid = np.arange(t[0], t[-1], 1.0 / rate_hz)
    return grid, np.interp(grid, t, x)


def _normalize(x: np.ndarray) -> np.ndarray:
    """Shift to average 0 and scale to spread 1, so units dont matter when comparing."""
    return (x - x.mean()) / (x.std() + 1e-8)


def find_time_offset(
    video_t: np.ndarray,
    video_speed: np.ndarray,
    imu_t: np.ndarray,
    imu_speed: np.ndarray,
    rate_hz: float = 100.0,
    max_offset_s: float = 30.0,
) -> tuple[float, float]:
    """
    Find how many seconds to add to video time to get wearable time.

    Both signals spike on every swing, so when they're lined up the spikes match.
    We try every offset up to max_offset_s and keep the one that matches best.

    Returns:
        (offset_seconds, match_score). score is 0 to 1, under ~0.3 means
        it probably didnt find a real match (do a sync clap, see notes)
    """
    _, v = _resample(video_t, video_speed, rate_hz)
    _, w = _resample(imu_t, imu_speed, rate_hz)
    v, w = _normalize(v), _normalize(w)

    max_lag = int(max_offset_s * rate_hz)
    best_lag, best_score = 0, -1.0
    for lag in range(-max_lag, max_lag + 1):
        # lag > 0 means the wearable started recording before the video
        if lag >= 0:
            a, b = v, w[lag:]
        else:
            a, b = v[-lag:], w
        n = min(len(a), len(b))
        if n < rate_hz * 2:  # need at least 2 seconds overlapping
            continue
        score = float(np.dot(a[:n], b[:n]) / n)
        if score > best_score:
            best_lag, best_score = lag, score

    return best_lag / rate_hz, best_score


def swing_imu_stats(imu: dict, start_s: float, end_s: float) -> dict:
    """
    IMU numbers for one swing (times are already in wearable time).

    Returns peak spin, estimated racket speed, peak accel, and whether the gyro maxed out.
    """
    mask = (imu["t"] >= start_s) & (imu["t"] <= end_s)
    if not mask.any():
        return {}
    spin = spin_speed(imu["gyro"][mask])
    acc = np.linalg.norm(imu["acc"][mask], axis=1)
    peak_spin = float(spin.max())
    # speed = spin (in radians per second) x distance from the wrist
    est_racket_mps = np.radians(peak_spin) * WRIST_TO_SWEETSPOT_M
    return {
        "peak_spin_dps": round(peak_spin, 1),
        "est_racket_speed_mph": round(est_racket_mps * 2.237, 1),
        "peak_accel_g": round(float(acc.max()), 2),
        "gyro_maxed_out": bool(np.abs(imu["gyro"][mask]).max() >= GYRO_LIMIT_DPS * 0.98),
    }


def attach_imu_to_swings(
    feature_sequence: list[dict],
    swings: list[tuple[int, int]],
    imu: dict,
    video_fps: float,
    speed_key: str = "right_wrist_speed",
) -> dict:
    """
    Main function. Lines up the wearable with the video and adds IMU stats to each swing.

    Args:
        feature_sequence: from feature_engineering.extract_feature_sequence()
        swings:    [(start, end)] list positions, ex. from data_generation.detect_swing_boundaries()
        imu:       from load_wearable_csv()
        video_fps: the fps the frames were taken at (real time, not slowed down)

    Returns:
        {"offset_s": ..., "match_score": ..., "swings": [{start, end, imu: {...}}, ...]}
    """
    video_t = np.arange(len(feature_sequence)) / video_fps
    video_speed = np.array([f["features"].get(speed_key, 0.0) for f in feature_sequence])

    offset, score = find_time_offset(video_t, video_speed, imu["t"], spin_speed(imu["gyro"]))

    out = []
    for start, end in swings:
        s = start / video_fps + offset
        e = end / video_fps + offset
        out.append({"start": start, "end": end, "imu": swing_imu_stats(imu, s, e)})

    return {"offset_s": round(offset, 3), "match_score": round(score, 3), "swings": out}
