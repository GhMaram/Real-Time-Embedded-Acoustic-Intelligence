
#ifndef ACOUSTIC_TYPES_H
#define ACOUSTIC_TYPES_H

#include <stdint.h>
#include <stdbool.h>

/* ==================================================
 * AcousticSense RT - Application Configuration
 * ================================================== */

#define AC_INFERENCE_PERIOD_MS       1000U
#define AC_DEFAULT_DEADLINE_MS        100U
#define AC_MIN_DEADLINE_MS             10U
#define AC_MAX_DEADLINE_MS           1000U

#define AC_WORKLOAD_PERIOD_MS          10U
#define AC_DEFAULT_WORKLOAD_PCT        25U

#define AC_DEFAULT_SAMPLES             50U
#define AC_MIN_SAMPLES                 10U
#define AC_MAX_SAMPLES                500U

#define AC_JOB_QUEUE_LENGTH             4U
#define AC_TELEMETRY_QUEUE_LENGTH       8U

/* Acoustic feature dimensions */

#define AC_FEATURE_FRAMES              61U
#define AC_FEATURE_BANDS               32U

#define AC_FEATURE_COUNT \
    (AC_FEATURE_FRAMES * AC_FEATURE_BANDS)

/* ==================================================
 * AI Model Types
 * ================================================== */

typedef enum
{
    AC_MODEL_FP32 = 0,
    AC_MODEL_INT8 = 1

} AcousticModel_t;

/* ==================================================
 * Classification Results
 * ================================================== */

typedef enum
{
    AC_CLASS_NORMAL  = 0,
    AC_CLASS_ANOMALY = 1,
    AC_CLASS_UNKNOWN = 2

} AcousticClass_t;

/* ==================================================
 * Experiment States
 * ================================================== */

typedef enum
{
    AC_STATE_READY = 0,
    AC_STATE_RUNNING,
    AC_STATE_STOPPED,
    AC_STATE_COMPLETED,
    AC_STATE_ERROR

} ExperimentState_t;

/* ==================================================
 * Experiment Configuration
 * ================================================== */

typedef struct
{
    uint32_t deadline_ms;
    uint32_t period_ms;
    uint32_t sample_count;
    uint8_t workload_pct;

} ExperimentConfig_t;

/* ==================================================
 * Inference Job
 * ReplayTask -> InferenceTask
 * ================================================== */

typedef struct
{
    uint32_t run_id;
    uint32_t sequence;
    uint32_t sample_index;

    uint32_t release_tick;
    uint32_t release_cycles;

    uint32_t deadline_ms;

} InferenceJob_t;

/* ==================================================
 * Inference Telemetry
 * InferenceTask -> CommTask
 * ================================================== */

typedef struct
{
    uint32_t run_id;
    uint32_t sequence;
    uint32_t sample_index;

    AcousticModel_t model;
    AcousticClass_t classification;

    float anomaly_score;

    uint32_t inference_us;
    uint32_t response_us;
    uint32_t deadline_us;
    uint32_t dropped_telemetry;

    uint8_t cpu_load_pct;

    bool cpu_load_valid;
    bool deadline_missed;
    bool inference_valid;
    bool inference_is_mock;

} Telemetry_t;

/* ==================================================
 * Experiment Statistics
 * ================================================== */

typedef struct
{
    uint32_t released_jobs;
    uint32_t processed_jobs;
    uint32_t successful_inferences;
    uint32_t deadline_misses;

    uint32_t dropped_jobs;
    uint32_t dropped_telemetry;
    uint32_t inference_errors;

    uint32_t max_inference_us;
    uint32_t max_response_us;

} ExperimentStats_t;

#endif /* ACOUSTIC_TYPES_H */
