#pragma once
#include <Arduino.h>
#include "swing.h"

void logger_init(const char* racket_tag);
void logger_log(SwingResult result, unsigned long timestamp);
void logger_close();