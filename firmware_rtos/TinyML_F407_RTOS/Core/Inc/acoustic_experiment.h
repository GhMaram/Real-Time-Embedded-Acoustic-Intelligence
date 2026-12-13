
#ifndef ACOUSTIC_EXPERIMENT_H
#define ACOUSTIC_EXPERIMENT_H

#include "acoustic_types.h"

/* Shared experiment snapshot */

typedef struct
{
    uint32_t run_id;

    ExperimentState_t state;
    ExperimentConfig_t config;
    ExperimentStats_t stats;

    bool stop_requested;
    bool releases_closed;

} ExperimentSnapshot_t;

/* Configuration validation */

bool AcousticExperiment_ValidateConfig(
    const ExperimentConfig_t *config
);

/* Experiment lifecycle */

bool AcousticExperiment_Begin(
    uint32_t run_id,
    const ExperimentConfig_t *config
);

bool AcousticExperiment_RequestStop(void);

bool AcousticExperiment_ShouldRelease(void);

void AcousticExperiment_CloseReleases(void);

void AcousticExperiment_Fail(void);

/* Statistics management */

void AcousticExperiment_RecordRelease(
    bool queued
);

void AcousticExperiment_RecordResult(
    const Telemetry_t *result,
    bool telemetry_queued
);

/* Thread-safe snapshot */

void AcousticExperiment_GetSnapshot(
    ExperimentSnapshot_t *snapshot
);

#endif /* ACOUSTIC_EXPERIMENT_H */
