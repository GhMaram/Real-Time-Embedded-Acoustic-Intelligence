
#include "acoustic_experiment.h"
#include "FreeRTOS.h"
#include "task.h"
#include <stddef.h>

/* ==================================================
 * Shared experiment state
 * ================================================== */

static ExperimentSnapshot_t experiment = {

    .run_id = 0U,

    .state = AC_STATE_READY,

    .config = {
        .deadline_ms = AC_DEFAULT_DEADLINE_MS,
        .period_ms = AC_INFERENCE_PERIOD_MS,
        .sample_count = AC_DEFAULT_SAMPLES,
        .workload_pct = AC_DEFAULT_WORKLOAD_PCT
    },

    .stop_requested = false,
    .releases_closed = false
};

/* ==================================================
 * Configuration validation
 * ================================================== */

bool AcousticExperiment_ValidateConfig(
    const ExperimentConfig_t *config)
{
    if (config == NULL)
    {
        return false;
    }

    if ((config->deadline_ms < AC_MIN_DEADLINE_MS) ||
        (config->deadline_ms > AC_MAX_DEADLINE_MS) ||
        ((config->deadline_ms % 10U) != 0U))
    {
        return false;
    }

    if ((config->sample_count < AC_MIN_SAMPLES) ||
        (config->sample_count > AC_MAX_SAMPLES) ||
        ((config->sample_count % 10U) != 0U))
    {
        return false;
    }

    if (config->period_ms != AC_INFERENCE_PERIOD_MS)
    {
        return false;
    }

    if ((config->workload_pct != 0U) &&
        (config->workload_pct != 25U) &&
        (config->workload_pct != 50U) &&
        (config->workload_pct != 75U))
    {
        return false;
    }

    return true;
}

/* ==================================================
 * Completion verification
 * Called only inside a critical section
 * ================================================== */

static void CheckCompletion(void)
{
    if ((experiment.state == AC_STATE_RUNNING) &&
        experiment.releases_closed &&
        (experiment.stats.processed_jobs ==
         experiment.stats.released_jobs))
    {
        experiment.state =
            experiment.stop_requested
            ? AC_STATE_STOPPED
            : AC_STATE_COMPLETED;
    }
}

/* ==================================================
 * Start a new experiment
 * ================================================== */

bool AcousticExperiment_Begin(
    uint32_t run_id,
    const ExperimentConfig_t *config)
{
    if ((run_id == 0U) ||
        (!AcousticExperiment_ValidateConfig(config)))
    {
        return false;
    }

    bool started = false;

    taskENTER_CRITICAL();

    if (experiment.state == AC_STATE_READY)
    {
        experiment.run_id = run_id;
        experiment.config = *config;

        experiment.stats = (ExperimentStats_t){0};

        experiment.stop_requested = false;
        experiment.releases_closed = false;

        experiment.state = AC_STATE_RUNNING;

        started = true;
    }

    taskEXIT_CRITICAL();

    return started;
}

/* ==================================================
 * Request experiment stop
 * ================================================== */

bool AcousticExperiment_RequestStop(void)
{
    bool accepted = false;

    taskENTER_CRITICAL();

    if ((experiment.state == AC_STATE_RUNNING) &&
        (!experiment.releases_closed))
    {
        experiment.stop_requested = true;
        accepted = true;
    }

    taskEXIT_CRITICAL();

    return accepted;
}

/* ==================================================
 * Check whether another job may be released
 * ================================================== */

bool AcousticExperiment_ShouldRelease(void)
{
    bool allowed;

    taskENTER_CRITICAL();

    uint32_t attempted =
        experiment.stats.released_jobs +
        experiment.stats.dropped_jobs;

    allowed =
        (experiment.state == AC_STATE_RUNNING) &&
        (!experiment.stop_requested) &&
        (!experiment.releases_closed) &&
        (attempted < experiment.config.sample_count);

    taskEXIT_CRITICAL();

    return allowed;
}

/* ==================================================
 * Record release result
 * ================================================== */

void AcousticExperiment_RecordRelease(
    bool queued)
{
    taskENTER_CRITICAL();

    if ((experiment.state == AC_STATE_RUNNING) &&
        (!experiment.releases_closed))
    {
        if (queued)
        {
            experiment.stats.released_jobs++;
        }
        else
        {
            experiment.stats.dropped_jobs++;
        }
    }

    taskEXIT_CRITICAL();
}

/* ==================================================
 * No more jobs will be released
 * ================================================== */

void AcousticExperiment_CloseReleases(void)
{
    taskENTER_CRITICAL();

    if (experiment.state == AC_STATE_RUNNING)
    {
        uint32_t attempted =
            experiment.stats.released_jobs +
            experiment.stats.dropped_jobs;

        experiment.releases_closed = true;

        if ((!experiment.stop_requested) &&
            (attempted != experiment.config.sample_count))
        {
            experiment.state = AC_STATE_ERROR;
        }
        else
        {
            CheckCompletion();
        }
    }

    taskEXIT_CRITICAL();
}

/* ==================================================
 * Record inference result
 * ================================================== */

void AcousticExperiment_RecordResult(
    const Telemetry_t *result,
    bool telemetry_queued)
{
    if (result == NULL)
    {
        return;
    }

    taskENTER_CRITICAL();

    if ((experiment.state == AC_STATE_RUNNING) &&
        (result->run_id == experiment.run_id))
    {
        experiment.stats.processed_jobs++;

        if (result->inference_valid)
        {
            experiment.stats.successful_inferences++;
        }
        else
        {
            experiment.stats.inference_errors++;
        }

        if (result->deadline_missed)
        {
            experiment.stats.deadline_misses++;
        }

        if (!telemetry_queued)
        {
            experiment.stats.dropped_telemetry++;
        }

        if (result->inference_us >
            experiment.stats.max_inference_us)
        {
            experiment.stats.max_inference_us =
                result->inference_us;
        }

        if (result->response_us >
            experiment.stats.max_response_us)
        {
            experiment.stats.max_response_us =
                result->response_us;
        }

        CheckCompletion();
    }

    taskEXIT_CRITICAL();
}

/* ==================================================
 * Fatal experiment failure
 * ================================================== */

void AcousticExperiment_Fail(void)
{
    taskENTER_CRITICAL();

    experiment.state = AC_STATE_ERROR;

    taskEXIT_CRITICAL();
}

/* ==================================================
 * Retrieve a consistent experiment snapshot
 * ================================================== */

void AcousticExperiment_GetSnapshot(
    ExperimentSnapshot_t *snapshot)
{
    if (snapshot == NULL)
    {
        return;
    }

    taskENTER_CRITICAL();

    *snapshot = experiment;

    taskEXIT_CRITICAL();
}
