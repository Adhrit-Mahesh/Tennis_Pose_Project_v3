#include <Arduino.h>
#include "imu.h"

#define MPU_ADDR 0x68
#define GYRO_SCALE 131.0  // degrees per second per LSB

void imu_init() {
  Wire.begin();
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0);  // wake up
  Wire.endTransmission(true);
  delay(100);
}

IMUData imu_read() {
  IMUData data;

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)MPU_ADDR, (size_t)14, true);

  int16_t raw_ax = Wire.read() << 8 | Wire.read();
  int16_t raw_ay = Wire.read() << 8 | Wire.read();
  int16_t raw_az = Wire.read() << 8 | Wire.read();
  Wire.read(); Wire.read();  // skip temperature
  int16_t raw_gx = Wire.read() << 8 | Wire.read();
  int16_t raw_gy = Wire.read() << 8 | Wire.read();
  int16_t raw_gz = Wire.read() << 8 | Wire.read();

  // convert to g and degrees/second
  data.ax = raw_ax / 16384.0;
  data.ay = raw_ay / 16384.0;
  data.az = raw_az / 16384.0;
  data.gx = raw_gx / GYRO_SCALE;
  data.gy = raw_gy / GYRO_SCALE;
  data.gz = raw_gz / GYRO_SCALE;

  return data;
}