
#ifndef ACOUSTIC_APP_H
#define ACOUSTIC_APP_H

#include "acoustic_types.h"
#include "cmsis_os2.h"

/* Application initialization */

bool AcousticApp_Init(void);
/* Periodic acoustic replay */

void AcousticApp_RunReplay(void);

/* Inference job communication */

osStatus_t AcousticApp_SendJob(
    const InferenceJob_t *job);

osStatus_t AcousticApp_ReceiveJob(
    InferenceJob_t *job);

/* Inference task execution */

void AcousticApp_RunInference(void);

/* Communication task execution */

void AcousticApp_RunComm(void);

/* Telemetry communication */

osStatus_t AcousticApp_SendTelemetry(
    const Telemetry_t *telemetry);

osStatus_t AcousticApp_ReceiveTelemetry(
    Telemetry_t *telemetry);

#endif /* ACOUSTIC_APP_H */
