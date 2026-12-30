#pragma once
#include <Wire.h>

struct IMUData {
  float ax, ay, az;  // accelerometer
  float gx, gy, gz;  // gyroscope (degrees/second)
};

void imu_init();
IMUData imu_read();