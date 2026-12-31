// Talks to the MPU-6050.
//
// The sensor takes a reading every 5 ms and stores it in its own memory (the "FIFO").
// We empty that memory whenever we get a chance. This way, if the SD card is busy
// for a moment, no readings are lost. It can hold about 0.4 seconds of them.

#include "imu.h"
#include <Wire.h>

#define MPU_ADDR     0x68
#define BYTES_EACH   12     // 3 accel + 3 gyro, 2 bytes each
#define FIFO_SIZE    1024

static bool write_reg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission(true) == 0;
}

static uint8_t read_bytes(uint8_t reg, uint8_t *out, uint8_t n) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0;
  uint8_t got = Wire.requestFrom((uint8_t)MPU_ADDR, (size_t)n, true);
  for (uint8_t i = 0; i < got && i < n; i++) out[i] = Wire.read();
  return got;
}

bool imu_init() {
  Wire.begin();
  Wire.setClock(100000);   // slow on purpose. it handles long, wiggly wires better

  write_reg(0x6B, 0x01);   // wake up, and use the gyro's clock (steadier)
  delay(100);

  write_reg(0x1A, 0x02);   // filter out vibration above ~94 Hz
  write_reg(0x19, 4);      // 1000 / (1 + 4) = 200 readings per second
  write_reg(0x1B, 0x18);   // gyro range  +-2000 deg/s (the old code left this at 250)
  write_reg(0x1C, 0x18);   // accel range +-16 g       (the old code left this at 2)
  write_reg(0x23, 0x78);   // store accel + gyro in the FIFO

  // read the ranges back, so a loose wire gets caught now and not after practice
  uint8_t gyro = 0, accel = 0;
  bool ok = read_bytes(0x1B, &gyro, 1) == 1 && read_bytes(0x1C, &accel, 1) == 1;
  return ok && gyro == 0x18 && accel == 0x18;
}

bool imu_start() {
  bool ok = write_reg(0x6A, 0x04);     // clear the FIFO
  delay(2);
  return write_reg(0x6A, 0x40) && ok;  // turn it on
}

int imu_waiting() {
  uint8_t b[2];
  if (read_bytes(0x72, b, 2) != 2) return IMU_LOST;
  uint16_t bytes = ((uint16_t)b[0] << 8) | b[1];
  if (bytes > FIFO_SIZE - BYTES_EACH) return IMU_FULL;   // full, so readings got overwritten
  return bytes / BYTES_EACH;
}

bool imu_next(Sample &s) {
  uint8_t b[BYTES_EACH];
  if (read_bytes(0x74, b, BYTES_EACH) != BYTES_EACH) return false;
  int16_t *v = &s.ax;
  for (uint8_t i = 0; i < 6; i++) v[i] = (int16_t)(((uint16_t)b[2 * i] << 8) | b[2 * i + 1]);
  return true;
}
