// Hip sensor. Records how your hips turn, 200 times a second.
//
// How to use it:
//   1. Turn it on. READY light blinks slowly = good to go.
//   2. Press the button. HIT light comes on. STAND STILL until it goes off (3 seconds).
//      That's how it learns which way is up, so it works however you clip it on.
//   3. READY light stays on = recording. Tap the sensor 3 times on camera, then play.
//   4. Tap it 3 times again at the end, then press the button to save.
//
// Fast blinking = something's wrong:
//   READY light = sensor problem      HIT light = SD card problem

#include <Arduino.h>
#include "imu.h"
#include "logger.h"

#define LED_READY    7
#define LED_HIT      6
#define BUTTON_PIN   4
#define STILL_MS     3000

static bool recording = false;
static unsigned long count = 0;       // readings so far. each one is SAMPLE_MS apart
static unsigned long started = 0;
static unsigned int gaps = 0;

static void stuck(int led, const __FlashStringHelper *why) {
  Serial.println(why);
  digitalWrite(LED_READY, LOW);
  digitalWrite(LED_HIT, LOW);
  while (true) {
    digitalWrite(led, !digitalRead(led));
    delay(100);
  }
}

// true once per press, ignoring the button's bounce
static bool pressed() {
  static bool was_down = false;
  static unsigned long changed = 0;
  bool down = digitalRead(BUTTON_PIN) == LOW;
  if (down != was_down && millis() - changed > 50) {
    was_down = down;
    changed = millis();
    return down;
  }
  return false;
}

static void start_recording() {
  if (!logger_open()) stuck(LED_HIT, F("Can't make a file on the SD card"));
  count = 0;
  gaps = 0;
  recording = true;
  imu_start();
  started = millis();
}

static void stop_recording() {
  recording = false;
  logger_close();
  digitalWrite(LED_HIT, LOW);
  Serial.print(count / 200);
  Serial.print(F(" seconds, gaps: "));
  Serial.println(gaps);
}

static void save_readings() {
  int n = imu_waiting();
  if (n < 0) {
    // the card was busy too long. start fresh and jump the clock forward to match
    gaps++;
    imu_start();
    count = (millis() - started) / SAMPLE_MS;
    return;
  }
  Sample s;
  while (n-- > 0 && imu_next(s)) {
    if (!logger_write(count * SAMPLE_MS, s)) stuck(LED_HIT, F("SD card stopped working"));
    count++;
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_READY, OUTPUT);
  pinMode(LED_HIT, OUTPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);

  if (!imu_init())    stuck(LED_READY, F("Can't find the MPU-6050. Check the wires"));
  if (!logger_init()) stuck(LED_HIT, F("Can't find the SD card"));
  Serial.println(F("Ready. Press the button, then stand still for 3 seconds"));
}

void loop() {
  if (pressed()) {
    if (recording) stop_recording();
    else start_recording();
  }

  if (recording) {
    save_readings();
    bool still = millis() - started < STILL_MS;
    digitalWrite(LED_HIT, still);
    digitalWrite(LED_READY, !still);
  } else {
    digitalWrite(LED_READY, (millis() / 1000) % 2);
  }
}
