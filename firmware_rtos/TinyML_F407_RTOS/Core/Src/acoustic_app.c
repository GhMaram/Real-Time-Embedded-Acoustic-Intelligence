#include "acoustic_app.h"
#include "acoustic_inference.h"
#include "acoustic_telemetry.h"
#include "acoustic_experiment.h"
#include "acoustic_timing.h"

/* Private queue handles */
static osMessageQueueId_t InferenceJobQueueHandle = NULL;
static osMessageQueueId_t TelemetryQueueHandle = NULL;
/* Queue attributes */
static const osMessageQueueAttr_t JobQueue_attributes = {
    .name = "InferenceJobQueue"
};

static const osMessageQueueAttr_t TelemetryQueue_attributes = {
    .name = "TelemetryQueue"
};

/* ==================================================
 * Initialize application resources
 * ================================================== */
bool AcousticApp_Init(void)
{
    if (osKernelGetState() != osKernelReady)
    {
        return false;
    }
    InferenceJobQueueHandle = osMessageQueueNew(
        AC_JOB_QUEUE_LENGTH,
        sizeof(InferenceJob_t),
        &JobQueue_attributes
    );
    if (InferenceJobQueueHandle == NULL)
    {
        return false;
    }
    TelemetryQueueHandle = osMessageQueueNew(
        AC_TELEMETRY_QUEUE_LENGTH,
        sizeof(Telemetry_t),
        &TelemetryQueue_attributes
    );
    if (TelemetryQueueHandle == NULL)
    {
        return false;
    }
    return true;
}

/* ==================================================
 * Inference job communication
 * ================================================== */
osStatus_t AcousticApp_SendJob(
    const InferenceJob_t *job)
{
    return osMessageQueuePut(
        InferenceJobQueueHandle,
        job,
        0U,
        0U
    );
}

osStatus_t AcousticApp_ReceiveJob(
    InferenceJob_t *job)
{
    return osMessageQueueGet(
        InferenceJobQueueHandle,
        job,
        NULL,
        osWaitForever
    );
}

/* ==================================================
 * Telemetry communication
 * ================================================== */
osStatus_t AcousticApp_SendTelemetry(
    const Telemetry_t *telemetry)
{
    return osMessageQueuePut(
        TelemetryQueueHandle,
        telemetry,
        0U,
        0U
    );
}

osStatus_t AcousticApp_ReceiveTelemetry(
    Telemetry_t *telemetry)
{
    return osMessageQueueGet(
        TelemetryQueueHandle,
        telemetry,
        NULL,
        osWaitForever
    );
}

/* ==================================================
 * Replay diagnostic counter
 * ================================================== */
static volatile uint32_t replay_resyncs = 0U;
/* ==================================================
 * Periodic inference job generation
 * ================================================== */
void AcousticApp_RunReplay(void)
{
    const ExperimentConfig_t config = {
        .deadline_ms = AC_DEFAULT_DEADLINE_MS,
        .period_ms = AC_INFERENCE_PERIOD_MS,
        .sample_count = AC_DEFAULT_SAMPLES,
        .workload_pct = AC_DEFAULT_WORKLOAD_PCT
    };
    const uint32_t run_id = 1U;
    if (!AcousticExperiment_Begin(run_id, &config))
    {
        AcousticExperiment_Fail();
        return;
    }
    const uint32_t period_ticks =
        (config.period_ms *
         osKernelGetTickFreq()) / 1000U;
    uint32_t next_release = osKernelGetTickCount();
    uint32_t sequence = 0U;
    replay_resyncs = 0U;
    while (AcousticExperiment_ShouldRelease())
    {
        InferenceJob_t job = {0};
        job.run_id = run_id;
        job.sequence = sequence + 1U;
        job.sample_index = sequence;
        job.release_tick = osKernelGetTickCount();
        job.release_cycles = AcousticTiming_Now();
        job.deadline_ms = config.deadline_ms;
        /* Release job without blocking */
        bool queued =
            (AcousticApp_SendJob(&job) == osOK);
        AcousticExperiment_RecordRelease(queued);
        sequence++;
        /* Check whether another release is needed */
        if (!AcousticExperiment_ShouldRelease())
        {
            break;
        }
        /* Maintain periodic scheduling */
        next_release += period_ticks;
        if (osDelayUntil(next_release) != osOK)
        {
            replay_resyncs++;
            osDelay(period_ticks);
            next_release = osKernelGetTickCount();
        }
    }
    /* No additional jobs will be released */
    AcousticExperiment_CloseReleases();
}

/* ==================================================
 * Inference diagnostic counter
 * ================================================== */
static volatile uint32_t inference_receive_errors = 0U;
/* ==================================================
 * Inference task implementation
 * ================================================== */
void AcousticApp_RunInference(void)
{
    if (!AcousticInference_Init())
    {
        AcousticExperiment_Fail();
        return;
    }
    for (;;)
    {
        InferenceJob_t job = {0};
        /* Wait for the next inference job */
        if (AcousticApp_ReceiveJob(&job) != osOK)
        {
            inference_receive_errors++;
            AcousticExperiment_Fail();
            return;
        }
        Telemetry_t result = {0};
        result.run_id = job.run_id;
        result.sequence = job.sequence;
        result.sample_index = job.sample_index;
        result.model = AcousticInference_GetModel();
        result.classification = AC_CLASS_UNKNOWN;
        result.inference_is_mock =
            (AC_INFERENCE_IS_MOCK != 0U);
        /* Record inference start */
        uint32_t start_cycles = AcousticTiming_Now();

        /* Execute inference backend */
        result.inference_valid =
            AcousticInference_Run(
                job.sample_index,
                &result.anomaly_score,
                &result.classification
            );

        /* Record inference completion */
        uint32_t end_cycles = AcousticTiming_Now();

        /* Calculate high-resolution elapsed times */
        result.inference_us =
            AcousticTiming_ElapsedUs(start_cycles, end_cycles);

        result.response_us =
            AcousticTiming_ElapsedUs(job.release_cycles, end_cycles);

        result.deadline_us =
            job.deadline_ms * 1000U;
        /* CPU utilization measurement */
        result.cpu_load_valid =
            AcousticTiming_CpuLoad(&result.cpu_load_pct);

        /* Deadline verification */
        result.deadline_missed =
            (result.response_us >
             result.deadline_us);
        /* Retrieve current experiment statistics */
        ExperimentSnapshot_t snapshot;
        AcousticExperiment_GetSnapshot(&snapshot);
        result.dropped_telemetry =
            snapshot.stats.dropped_telemetry;
        /* Non-blocking telemetry transmission */
        bool telemetry_queued =
            (AcousticApp_SendTelemetry(&result)
             == osOK);
        /* Centralized statistics update */
        AcousticExperiment_RecordResult(
            &result,
            telemetry_queued
        );
    }
}

/* ==================================================
 * Communication diagnostic variables
 * ================================================== */
static volatile uint32_t comm_received = 0U;
static volatile uint32_t comm_formatted = 0U;
static volatile uint32_t comm_receive_errors = 0U;
static volatile uint32_t comm_format_errors = 0U;
static volatile uint32_t comm_last_sequence = 0U;
static volatile ExperimentSnapshot_t comm_last_snapshot;
static volatile char comm_last_json[
    AC_TELEMETRY_BUFFER_SIZE
] = {0};
/* ==================================================
 * Communication task implementation
 * ================================================== */
void AcousticApp_RunComm(void)
{
    Telemetry_t result = {0};
    char message[AC_TELEMETRY_BUFFER_SIZE];
    for (;;)
    {
        /* Wait for inference telemetry */
        if (AcousticApp_ReceiveTelemetry(&result) != osOK)
        {
            comm_receive_errors++;
            osDelay(1U);
            continue;
        }
        comm_received++;
        /* Retrieve current experiment state */
        ExperimentSnapshot_t snapshot;
        AcousticExperiment_GetSnapshot(&snapshot);
        comm_last_snapshot = snapshot;
        /* Convert telemetry into JSON */
        if (!AcousticTelemetry_Format(
                &result,
                message,
                sizeof(message)))
        {
            comm_format_errors++;
            continue;
        }
        /* Store the last JSON message for debugging */
        for (size_t i = 0U; i < sizeof(message); i++)
        {
            comm_last_json[i] = message[i];
            if (message[i] == '\0')
            {
                break;
            }
        }
        comm_last_sequence = result.sequence;
        comm_formatted++;
        /* Future UART transmission will be added here */
    }
}
