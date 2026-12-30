#include <Arduino.h>
#include "imu.h"
#include "swing.h"
#include "logger.h"

#define LED_READY  7
#define LED_HIT    6
#define BUTTON_PIN 4

#define RACKET_TAG "Yonex Ezone Feel (Head Velocity MLT @ 52 lb)"  // change for different rackets
//Second Racket: 
//Third Racket: 

enum CalibState {
  CALIB_FOREHAND,
  CALIB_BACKHAND,
  CALIB_DONE
};

CalibState calib_state = CALIB_FOREHAND;
bool collecting = false;
unsigned long collect_start = 0;
#define COLLECT_MS 5000

void setup() {
  Serial.begin(9600);
  while (!Serial);

  pinMode(LED_READY, OUTPUT);
  pinMode(LED_HIT, OUTPUT);
  pinMode(BUTTON_PIN, INPUT_PULLUP);

  // test LEDs on startup
  Serial.println("Testing LEDs...");
  digitalWrite(LED_READY, HIGH);
  delay(500);
  digitalWrite(LED_READY, LOW);
  digitalWrite(LED_HIT, HIGH);
  delay(500);
  digitalWrite(LED_HIT, LOW);
  Serial.println("LED test done!");

  imu_init();
  swing_init();
 logger_init(RACKET_TAG);

  Serial.println("=== CALIBRATION MODE ===");
  Serial.println("Press button and swing a FOREHAND");
}

void loop() {
  IMUData data = imu_read();
  unsigned long now = millis();

  // --- calibration phase ---
  if (!swing_is_calibrated()) {
    bool btn = digitalRead(BUTTON_PIN) == LOW;

    if (btn && !collecting) {
      collecting = true;
      collect_start = now;
      digitalWrite(LED_READY, HIGH);

      if (calib_state == CALIB_FOREHAND) {
        Serial.println("Swing your FOREHAND now — 5 seconds!");
      } else {
        Serial.println("Swing your BACKHAND now — 5 seconds!");
      }
    }

    if (collecting) {
      if (calib_state == CALIB_FOREHAND) {
        swing_calibrate_forehand(data);
      } else {
        swing_calibrate_backhand(data);
      }

      if (now - collect_start > COLLECT_MS) {
        collecting = false;
        digitalWrite(LED_READY, LOW);

        if (calib_state == CALIB_FOREHAND) {
          calib_state = CALIB_BACKHAND;
          Serial.println("Got it! Now press button and swing a BACKHAND");
        } else {
          swing_finish_calibration();
          calib_state = CALIB_DONE;
          // flash both LEDs to celebrate
          for (int i = 0; i < 3; i++) {
            digitalWrite(LED_READY, HIGH);
            digitalWrite(LED_HIT, HIGH);
            delay(200);
            digitalWrite(LED_READY, LOW);
            digitalWrite(LED_HIT, LOW);
            delay(200);
          }
          Serial.println("Session started — swing away!");
        }
      }
    }
    return;
  }

  // --- normal detection phase ---
  SwingResult result = swing_detect(data);

  if (result.shot != NONE) {
    digitalWrite(LED_HIT, HIGH);
    logger_log(result, now);
    delay(200);
    digitalWrite(LED_HIT, LOW);
  }

  delay(10);
}