"""
features.py
Turns the 3D body points of one swing into one list of numbers for the model.

  1. flip lefties so everyone swings like a righty
  2. smooth the points and fill in frames where no body was found
  3. find contact (fastest hitting hand) and cut out the swing around it
  4. AUTO-SLOW: rebuild the swing as N_STEPS evenly spaced poses, filling in
     the in-between ones. Slow-mo and normal video end up the same length.
  5. turn the player to face a standard direction so camera angle matters less
  6. measure positions, 3D joint angles and hand speed at each step
"""
import numpy as np
from scipy.signal import find_peaks

# poses = the body in every frame: poses[frame, body part, x/y/z]. poses[:, RW] is the right wrist the whole time
# L/R = left/right, then S shoulder, E elbow, W wrist, H hip, K knee, A ankle
NOSE, LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA = range(13)
SWAP = [NOSE, RS, LS, RE, LE, RW, LW, RH, LH, RK, LK, RA, LA]
N_STEPS = 12   # poses kept per swing
BEFORE = 4.5   # how much swing to keep before contact, in torso lengths of hand travel
AFTER = 3.0    # and after


def flip_lefty(poses):
    """Mirror left/right so a lefty swing looks like a righty one."""
    poses = poses[:, SWAP].copy()
    poses[..., 0] *= -1
    return poses


def fill_gaps(poses):
    """Fill missing frames by drawing a line between the good ones. None if there are too few."""
    ok = ~np.isnan(poses[:, 0, 0])
    if ok.sum() < 5:
        return None
    frame_numbers = np.arange(len(poses))
    flat = poses.reshape(len(poses), -1)
    return np.stack([np.interp(frame_numbers, frame_numbers[ok], flat[ok, column]) for column in range(flat.shape[1])], 1).reshape(poses.shape)


def smooth(poses, width):
    """Gaussian smoothing over time. width is in frames."""
    if width < 0.3:
        return poses
    reach = int(np.ceil(width * 3))
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / width) ** 2)
    weights /= weights.sum()
    pad = np.concatenate([np.repeat(poses[:1], reach, 0), poses, np.repeat(poses[-1:], reach, 0)])
    return np.apply_along_axis(lambda column: np.convolve(column, weights, "valid"), 0, pad)


def resample(poses, pos):
    """Poses at any (fractional) frame positions, by blending the frames on each side."""
    pos = np.clip(pos, 0, len(poses) - 1)
    before = np.floor(pos).astype(int)
    after = np.minimum(before + 1, len(poses) - 1)
    blend = (pos - before)[:, None, None]
    return poses[before] * (1 - blend) + poses[after] * blend


def hand_step(poses):
    """How far the hitting hand moved since the last frame, measured from the shoulders."""
    hand = poses[:, RW] - (poses[:, LS] + poses[:, RS]) / 2
    return np.r_[0, np.linalg.norm(np.diff(hand, axis=0), axis=1)]


def torso_length(poses):
    return np.median(np.linalg.norm((poses[:, LS] + poses[:, RS]) / 2 - (poses[:, LH] + poses[:, RH]) / 2, axis=1))


def find_contact(poses, width=1.0):
    """Contact is about where the hitting hand moves fastest."""
    return int(np.argmax(smooth(hand_step(poses)[:, None], width)[:, 0]))


def cut_swing(poses, contact=None, shift=0.0, stretch=1.0):
    """
    N_STEPS poses covering the swing around contact.
    The swing is measured in distance the hand travels, not in time,
    so it comes out the same at any video speed.
    """
    hit = find_contact(poses) if contact is None else contact
    travel = np.cumsum(hand_step(poses) + 1e-6)
    want = travel[hit] + torso_length(poses) * (np.linspace(-BEFORE, AFTER, N_STEPS) * stretch + shift)
    return resample(poses, np.interp(want, travel, np.arange(len(poses))))


def auto_smooth(poses):
    """
    Pick the smoothing from how many frames the swing takes up.
    Slow-mo has lots of frames per swing (smooth more), normal video has few (barely smooth).
    Works from the motion itself, so it doesnt matter what fps the file says.
    """
    width = 8.0   # start very smooth and work down, so jittery points cant fool it
    for _ in range(3):
        smoothed = smooth(poses, width)
        hit = find_contact(smoothed, max(1.0, width))
        travel = np.cumsum(hand_step(smoothed) + 1e-6)
        size = torso_length(smoothed)
        start, end = np.interp([travel[hit] - BEFORE * size, travel[hit] + AFTER * size], travel, np.arange(len(poses)))
        width = float(np.clip((end - start) * 0.025, 0.4, 8))
    return width


def turn(poses, angle):
    cos, sin = np.cos(angle), np.sin(angle)
    turned = poses.copy()
    turned[..., 0] = cos * poses[..., 0] + sin * poses[..., 2]
    turned[..., 2] = -sin * poses[..., 0] + cos * poses[..., 2]
    return turned


def facing(poses):
    """Which way the body points (one number for the whole swing, so body turn is kept)."""
    across = (poses[:, RH] - poses[:, LH]) + (poses[:, RS] - poses[:, LS])
    across = across / (np.linalg.norm(across[:, [0, 2]], axis=1, keepdims=True) + 1e-6)
    average = across.mean(0)
    return np.arctan2(average[2], average[0])


def angle3d(poses, end1, joint, end2):
    side1, side2 = poses[:, end1] - poses[:, joint], poses[:, end2] - poses[:, joint]
    cos = (side1 * side2).sum(1) / (np.linalg.norm(side1, axis=1) * np.linalg.norm(side2, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def describe(poses, yaw_noise=0.0):
    """N_STEPS poses in, one flat list of numbers out."""
    hips = (poses[:, LH] + poses[:, RH]) / 2
    poses = poses - hips[:, None]
    poses = poses / (np.median(np.linalg.norm((poses[:, LS] + poses[:, RS]) / 2, axis=1)) + 1e-6)
    poses = turn(poses, facing(poses) + yaw_noise)
    out = [poses[:, [NOSE, LS, RS, LE, RE, LW, RW]].reshape(len(poses), -1)]
    ang = [(RS, RE, RW), (LS, LE, LW), (RE, RS, RH), (LE, LS, LH), (RH, RK, RA), (LH, LK, LA), (RS, RH, RK)]
    out.append(np.stack([angle3d(poses, *joints) for joints in ang], 1) / 90)
    out.append(np.linalg.norm(poses[:, RW] - poses[:, LW], axis=1)[:, None])           # hands together?
    out.append((poses[:, [RW, LW, RE], 1] - poses[:, [NOSE], 1]))                       # hand height vs head
    # body turn compared to the middle of the swing. angles wrap, so use sin and cos
    for left, right in ((LS, RS), (LH, RH)):
        across = poses[:, right] - poses[:, left]
        th = np.arctan2(across[:, 2], across[:, 0])
        out.append(np.stack([np.sin(th), np.cos(th)], 1))
    return np.concatenate(out, 1).ravel().astype(np.float32)


def clean(world, hand):
    """Raw 3D points -> flipped, filled and smoothed. None if the body was barely visible."""
    poses = fill_gaps(world[..., :3].astype(float))
    if poses is None:
        return None
    if hand == "left":
        poses = flip_lefty(poses)
    return smooth(poses, auto_smooth(poses))


def swing_features(world, hand="right", rng=None):
    """(frames, 13, 3+) 3D points of one swing -> feature list, or None if no body."""
    poses = clean(world, hand)
    if poses is None:
        return None
    if rng is None:
        return describe(cut_swing(poses))
    # training only: small random changes so the model cant rely on perfect timing or angle
    changed = cut_swing(poses, shift=rng.normal(0, 0.12), stretch=rng.uniform(0.85, 1.15))
    return describe(changed, yaw_noise=rng.normal(0, 0.2))


def swing_length(poses):
    """
    About how many frames one swing takes in this video. That's all we need to know about its speed.
    Looks at short pieces of the video, and tries longer ones until a whole swing fits inside.
    (Judging the whole video at once blurs out quick swings when there are a lot of them.)
    """
    piece = 60
    while True:
        pieces = max(1, round(len(poses) / piece))
        found = []
        for part in np.array_split(poses, pieces):
            if len(part) > 10:
                top_speed = hand_step(smooth(part, max(1, piece / 45))).max()
                found.append((top_speed, auto_smooth(part) / 0.025))
        found.sort(reverse=True)
        # only trust the half with the fastest movement. the rest is standing around
        frames = float(np.median([length for _, length in found[:max(1, (len(found) + 1) // 2)]]))
        if pieces == 1 or piece >= 2 * frames:
            return frames
        piece *= 1.5


MAX_GONE = 0.25   # how much of a swing the body can be missing for


def from_behind(swings):
    """True if the camera was behind the player. swings = output of find_swings()."""
    if not swings:
        return False
    across = [np.median((poses[:, LS, 0] - poses[:, RS, 0]) / np.linalg.norm(poses[:, LS] - poses[:, RS], axis=1)) for _, poses, _ in swings]
    return bool(np.median(across) < -0.2)   # facing us, your left shoulder is on our right


def find_swings(world, hand="right"):
    """
    Every swing in a video. Returns [(frame, poses, contact)]:
      frame   = where contact is in the video
      poses   = the cleaned 3D points of just that swing
      contact = where contact is inside poses
    Returns None if the body was barely visible.

    A swing is a burst of hand speed with a real slow-down on both sides,
    so shaky points during one serve dont get counted as several swings.
    If the body was out of the frame for a lot of it, it isnt a swing. It's someone
    walking off or picking up the phone, and the points are just guesses.
    """
    gone = np.isnan(world[:, 0, 0])
    poses = fill_gaps(world[..., :3].astype(float))
    if poses is None:
        return None
    if hand == "left":
        poses = flip_lefty(poses)
    frames = swing_length(poses)
    speed = smooth(hand_step(smooth(poses, float(np.clip(0.025 * frames, 0.4, 8))))[:, None], max(1.0, 0.08 * frames))[:, 0]
    speed = np.r_[0, speed / speed.max(), 0]
    peaks, _ = find_peaks(speed, height=0.35, prominence=0.4, distance=max(1, 0.5 * frames))
    peaks = [int(spot) - 1 for spot in peaks]

    swings = []
    for i, peak in enumerate(peaks):
        # cut out this swing, but never past the halfway point to the next one
        start = max(0, int(peak - 1.6 * frames), (peaks[i - 1] + peak) // 2 if i > 0 else 0)
        end = min(len(poses), int(peak + 1.2 * frames), (peaks[i + 1] + peak) // 2 if i < len(peaks) - 1 else len(poses))
        if end - start < 8:
            continue
        one = smooth(poses[start:end], auto_smooth(poses[start:end]))   # smooth each swing for its own speed
        contact = find_contact(one)
        frame = start + contact
        if gone[max(0, int(frame - frames)):int(frame + 0.5 * frames) + 1].mean() > MAX_GONE:
            continue
        swings.append((frame, one, contact))
    return swings
