#include <Arduino.h>
#include "logger.h"
#include <SPI.h>
#include <SD.h>

#define CS_PIN 10

static File logFile;
static char filename[16];

void logger_init(const char* racket_tag) {
  if (!SD.begin(CS_PIN)) {
    Serial.println("SD card FAILED in logger");
    return;
  }

  int session = 1;
  while (true) {
    snprintf(filename, sizeof(filename), "S%03d.csv", session);
    if (!SD.exists(filename)) break;
    session++;
  }

  logFile = SD.open(filename, FILE_WRITE);
  if (logFile) {
    logFile.print("racket,");
    logFile.println(racket_tag);
    logFile.println("timestamp_ms,shot_type,speed_mph,follow_through");
    logFile.flush();
    Serial.print("Racket: ");
    Serial.println(racket_tag);
    Serial.print("Logging to: ");
    Serial.println(filename);
  } else {
    Serial.println("Could not create log file");
  }
}

void logger_log(SwingResult result, unsigned long timestamp) {
  if (!logFile) return;

  logFile.print(timestamp);
  logFile.print(",");
  logFile.print(shot_name(result.shot));
  logFile.print(",");
  logFile.print(result.speed_mph);
  logFile.print(",");
  logFile.println(result.follow_through ? "GOOD" : "INCOMPLETE");
  logFile.flush();

  Serial.print("Logged: ");
  Serial.print(shot_name(result.shot));
  Serial.print(" | ");
  Serial.print(result.speed_mph);
  Serial.println(" mph");
}

void logger_close() {
  if (logFile) {
    logFile.close();
    Serial.println("Log file closed.");
  }
}