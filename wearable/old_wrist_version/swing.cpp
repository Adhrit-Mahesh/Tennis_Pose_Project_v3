#include <Arduino.h>
#include "swing.h"
#include <math.h>

#define SWING_THRESHOLD    30.0
#define COOLDOWN_MS        1000
#define RACKET_LENGTH_M    0.68
#define DEG_TO_RAD         0.01745329
#define PEAK_HOLD_MS       150
#define MIN_PEAK_SPEED     3.0
#define NEUTRAL_ZONE       15.0  // gz must pass through this before next shot

// calibration
static float forehand_dir = 1.0;   // +1 or -1
static float backhand_dir = -1.0;
static float forehand_peak = 0;
static float backhand_peak = 0;
static bool calibrated = false;

// swing state
static unsigned long last_swing_time = 0;
static float peak_gz = 0;
static float peak_speed = 0;
static unsigned long peak_time = 0;
static bool tracking = false;
static ShotType tracked_shot = NONE;
static bool in_neutral = true;  // start in neutral

void swing_init() {
  tracking = false;
  peak_gz = 0;
  peak_speed = 0;
  calibrated = false;
  in_neutral = true;
}

bool swing_is_calibrated() {
  return calibrated;
}

void swing_calibrate_forehand(IMUData data) {
  if (abs(data.gz) > abs(forehand_peak)) {
    forehand_peak = data.gz;
  }
}

void swing_calibrate_backhand(IMUData data) {
  if (abs(data.gz) > abs(backhand_peak)) {
    backhand_peak = data.gz;
  }
}

void swing_finish_calibration() {
  forehand_dir = (forehand_peak > 0) ? 1.0 : -1.0;
  backhand_dir = (backhand_peak > 0) ? 1.0 : -1.0;
  calibrated = true;

  Serial.print("Forehand direction: ");
  Serial.println(forehand_peak);
  Serial.print("Backhand direction: ");
  Serial.println(backhand_peak);
  Serial.println("CALIBRATION COMPLETE — ready to play!");
}

float calculate_speed_mph(float gx, float gy, float gz) {
  float angular_vel = sqrt(gx*gx + gy*gy + gz*gz);
  float speed_ms = angular_vel * DEG_TO_RAD * RACKET_LENGTH_M;
  return speed_ms * 2.237;
}

ShotType classify_shot(float gz) {
  float dir = (gz > 0) ? 1.0 : -1.0;
  if (dir == forehand_dir) return FOREHAND;
  if (dir == backhand_dir) return BACKHAND;
  return NONE;
}

SwingResult swing_detect(IMUData data) {
  SwingResult result = {NONE, 0.0, false};
  if (!calibrated) return result;

  unsigned long now = millis();
  if (now - last_swing_time < COOLDOWN_MS) return result;

  float speed = calculate_speed_mph(data.gx, data.gy, data.gz);
  float abs_gz = abs(data.gz);

  // track whether we've returned to neutral zone
  if (abs_gz < NEUTRAL_ZONE) {
    in_neutral = true;
  }

  // only detect new swing if we've passed through neutral
  if (!tracking && in_neutral && abs_gz > SWING_THRESHOLD) {
    tracking = true;
    in_neutral = false;  // must return to neutral before next shot
    peak_gz = data.gz;
    peak_speed = speed;
    peak_time = now;
    tracked_shot = classify_shot(data.gz);
    return result;
  }

  if (tracking) {
    if (abs_gz > abs(peak_gz)) {
      peak_gz = data.gz;
      peak_speed = speed;
      peak_time = now;
    }

    // confirm shot after peak
    if (now - peak_time > PEAK_HOLD_MS && peak_speed > MIN_PEAK_SPEED) {
      bool good_followthrough = speed < peak_speed * 0.5;

      result.shot = tracked_shot;
      result.speed_mph = peak_speed;
      result.follow_through = good_followthrough;

      tracking = false;
      peak_gz = 0;
      peak_speed = 0;
      last_swing_time = now;
    }

    // abort if signal drops without real peak
    if (abs_gz < SWING_THRESHOLD * 0.3 && now - peak_time > 300) {
      tracking = false;
      peak_gz = 0;
      peak_speed = 0;
    }
  }

  return result;
}

const char* shot_name(ShotType shot) {
  switch(shot) {
    case FOREHAND: return "FOREHAND";
    case BACKHAND: return "BACKHAND";
    case SERVE:    return "SERVE";
    default:       return "NONE";
  }
}