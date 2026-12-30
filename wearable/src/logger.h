#pragma once
#include "imu.h"

bool logger_init();                              // false if there's no SD card
bool logger_open();                              // start a new file: H001.CSV, H002.CSV, ...
bool logger_write(unsigned long ms, const Sample &s);  // false if the card stopped working
void logger_close();
