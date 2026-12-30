// Saves every reading to the SD card. All the math happens later, in Python (src/hip.py).

#include "logger.h"
#include <SPI.h>
#include <SD.h>

#define CS_PIN        10
#define SAVE_EVERY    400   // make sure it's really on the card every 2 seconds

static File file;
static unsigned int since_save = 0;

bool logger_init() {
  return SD.begin(CS_PIN);
}

bool logger_open() {
  char name[13];
  for (int i = 1; i <= 999; i++) {
    snprintf(name, sizeof(name), "H%03d.CSV", i);
    if (SD.exists(name)) continue;
    file = SD.open(name, FILE_WRITE);
    if (!file) return false;
    file.println(F("time_ms,ax_raw,ay_raw,az_raw,gx_raw,gy_raw,gz_raw"));
    file.flush();
    since_save = 0;
    Serial.print(F("Recording to "));
    Serial.println(name);
    return true;
  }
  return false;
}

bool logger_write(unsigned long ms, const Sample &s) {
  // build the whole line first. one big write is much faster than 13 small ones
  char line[56];
  int n = snprintf(line, sizeof(line), "%lu,%d,%d,%d,%d,%d,%d\n",
                   ms, s.ax, s.ay, s.az, s.gx, s.gy, s.gz);
  if (file.write((const uint8_t *)line, n) != (size_t)n) return false;
  if (++since_save >= SAVE_EVERY) {
    file.flush();
    since_save = 0;
  }
  return true;
}

void logger_close() {
  file.close();
  Serial.println(F("Saved."));
}
