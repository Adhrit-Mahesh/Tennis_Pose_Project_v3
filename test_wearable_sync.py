# quick check that wearable_sync can find a known time offset using fake data
import numpy as np
from src.wearable_sync import find_time_offset, swing_imu_stats

rng = np.random.default_rng(0)
true_offset = 3.7  # wearable started 3.7 seconds before the video

# fake video: 30 fps, 40 seconds, a swing spike every ~4-6 seconds
fps = 30
video_t = np.arange(0, 40, 1 / fps)
swing_times = np.cumsum(rng.uniform(4, 6, 8))
video_speed = sum(3 * np.exp(-((video_t - st) ** 2) / 0.02) for st in swing_times)
video_speed += rng.normal(0, 0.2, len(video_t))

# fake wearable: 100 Hz, same swings but shifted by true_offset, different units
imu_t = np.arange(0, 50, 0.01)
imu_spin = sum(1500 * np.exp(-((imu_t - (st + true_offset)) ** 2) / 0.015) for st in swing_times)
imu_spin += rng.normal(0, 40, len(imu_t))

offset, score = find_time_offset(video_t, video_speed, imu_t, imu_spin)
print(f"true offset {true_offset}s, found {offset:.2f}s, match score {score:.2f}")
assert abs(offset - true_offset) < 0.05

gyro = np.zeros((len(imu_t), 3)); gyro[:, 2] = imu_spin
imu = {"t": imu_t, "gyro": gyro, "acc": np.ones((len(imu_t), 3))}
print(swing_imu_stats(imu, swing_times[0] + true_offset - 0.5, swing_times[0] + true_offset + 0.5))
print("ok")
