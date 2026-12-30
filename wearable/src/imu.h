#pragma once
#include <Arduino.h>

// one reading, straight from the sensor (not converted yet)
// accel: 2048 = 1 g      gyro: 16.4 = 1 degree per second
struct Sample {
  int16_t ax, ay, az;
  int16_t gx, gy, gz;
};

#define SAMPLE_MS 5  // one reading every 5 ms = 200 per second

bool imu_init();            // false if the sensor isn't answering
void imu_start();           // empty the sensor's memory and start fresh
int  imu_waiting();         // how many readings are ready. -1 if we were too slow and lost some
bool imu_next(Sample &s);   // get the oldest reading
