#pragma once
#include "imu.h"

enum ShotType {
  NONE,
  FOREHAND,
  BACKHAND,
  SERVE
};

struct SwingResult {
  ShotType shot;
  float speed_mph;
  bool follow_through;
};

void swing_init();
bool swing_is_calibrated();
void swing_calibrate_forehand(IMUData data);
void swing_calibrate_backhand(IMUData data);
void swing_finish_calibration();
SwingResult swing_detect(IMUData data);
const char* shot_name(ShotType shot);