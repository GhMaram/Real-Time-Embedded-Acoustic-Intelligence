#ifndef ACOUSTIC_TIMING_H
#define ACOUSTIC_TIMING_H
#include <stdint.h>
#include <stdbool.h>
uint32_t AcousticTiming_Now(void);
uint32_t AcousticTiming_ElapsedUs(uint32_t start, uint32_t end);
void AcousticTiming_RuntimeStart(void);
uint32_t AcousticTiming_RuntimeNow(void);
bool AcousticTiming_CpuLoad(uint8_t *pct);
#endif
