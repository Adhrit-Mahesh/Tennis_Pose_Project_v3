// Hip sensor. Records how your hips turn, 200 times a second.
//
// How to use it:
//   1. Turn it on. Light blinks slowly = good to go.
//   2. Press the button. Light goes off = STAND STILL until it comes back on (3 seconds).
//      That's how it learns which way is up, so it works however you clip it on.
//   3. Light stays on = recording. Tap the sensor 3 times on camera, then play.
//   4. Tap it 3 times again at the end, then press the button to save.
//
// The Serial Monitor says what it's doing at every step. If it ever goes quiet
// while recording, the board froze: press its reset button.

#include <Arduino.h>
#include "imu.h"
#include "logger.h"

#define LIGHT        7
#define LIGHT_2      6      // does the same as the first one, so either works
#define BUTTON_PIN   4
#define STILL_MS     3000

static bool recording = false;
static bool start_fresh = false;      // a reading got garbled, so empty the sensor's memory
static unsigned long count = 0;       // readings so far. each one is SAMPLE_MS apart
static unsigned long missed = 0;      // readings we never got
static unsigned long started = 0;
static unsigned long last_reading = 0;
static unsigned long last_print = 0;

static void light(bool on) {
  digitalWrite(LIGHT, on);
  digitalWrite(LIGHT_2, on);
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

static void print_progress() {
  Serial.print(count / 200);
  Serial.print(F(" seconds, readings missed: "));
  Serial.println(missed);
}

static void start_recording() {
  Serial.println(F("Button pressed. Making a file..."));
  if (!logger_open()) {
    Serial.println(F("Can't make a file on the SD card. Check it, then press reset"));
    return;
  }
  count = 0;
  missed = 0;
  start_fresh = !imu_start();
  started = last_reading = last_print = millis();
  recording = true;
  Serial.println(F("Stand still..."));
}

static void stop_recording() {
  recording = false;
  logger_close();
  Serial.println(F("Saved."));
  print_progress();
}

// Some readings got lost. Empty the sensor's memory and move the clock up to now.
static void skip_ahead() {
  start_fresh = !imu_start();         // if that didn't get through, try again next time
  unsigned long now = (millis() - started) / SAMPLE_MS;
  if (now <= count) return;           // the clock can never go backwards
  missed += now - count;
  count = now;
}

static void save_readings() {
  if (millis() - last_reading > 500) {
    Serial.println(F("No readings from the sensor. Trying again..."));
    imu_init();
    start_fresh = true;
    last_reading = millis();
  }
  int n = imu_waiting();
  if (start_fresh || n == IMU_FULL) { skip_ahead(); return; }

  Sample s;
  while (n-- > 0) {
    if (!imu_next(s)) { start_fresh = true; return; }
    if (!logger_write(count * SAMPLE_MS, s)) {
      Serial.println(F("The SD card stopped working. Check it, then press reset"));
      recording = false;
      return;
    }
    count++;
    last_reading = millis();
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LIGHT, OUTPUT);
  pinMode(LIGHT_2, OUTPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);

  Serial.println();
  Serial.println(F("Starting up"));
  while (!imu_init())    { Serial.println(F("Can't find the sensor. Trying again...")); delay(1000); }
  Serial.println(F("Sensor: good"));
  while (!logger_init()) { Serial.println(F("Can't find the SD card. Trying again...")); delay(1000); }
  Serial.println(F("SD card: good"));
  Serial.println(F("Ready. Press the button, then stand still for 3 seconds"));
}

void loop() {
  if (pressed()) {
    if (recording) stop_recording();
    else start_recording();
  }

  if (recording) {
    save_readings();
    light(millis() - started > STILL_MS);
    if (millis() - last_print > 2000) {
      last_print = millis();
      print_progress();
    }
  } else {
    light((millis() / 1000) % 2);
  }
}
