
#include "acoustic_telemetry.h"
#include <stdio.h>

/* ==================================================
 * Boolean to JSON representation
 * ================================================== */

static const char *JsonBool(bool value)
{
    return value ? "true" : "false";
}

/* ==================================================
 * Model identification
 * ================================================== */

static const char *ModelName(AcousticModel_t model)
{
    switch (model)
    {
        case AC_MODEL_FP32:
            return "fp32";

        case AC_MODEL_INT8:
            return "int8";

        default:
            return "unknown";
    }
}

/* ==================================================
 * Classification identification
 * ================================================== */

static const char *ClassName(AcousticClass_t classification)
{
    switch (classification)
    {
        case AC_CLASS_NORMAL:
            return "normal";

        case AC_CLASS_ANOMALY:
            return "anomaly";

        default:
            return "unknown";
    }
}

/* ==================================================
 * Convert telemetry into NDJSON
 * ================================================== */

bool AcousticTelemetry_Format(
    const Telemetry_t *telemetry,
    char *buffer,
    size_t buffer_size)
{
    if ((telemetry == NULL) ||
        (buffer == NULL) ||
        (buffer_size == 0U))
    {
        return false;
    }

    buffer[0] = '\0';

    char score[16] = "null";
    char cpu[8] = "null";

    /* Format the anomaly score without float printf */

    if (telemetry->inference_valid)
    {
        if (!(telemetry->anomaly_score >= 0.0f &&
              telemetry->anomaly_score <= 1.0f))
        {
            return false;
        }

        uint32_t score_milli = (uint32_t)(
            telemetry->anomaly_score * 1000.0f + 0.5f
        );

        snprintf(
            score,
            sizeof(score),
            "%lu.%03lu",
            (unsigned long)(score_milli / 1000U),
            (unsigned long)(score_milli % 1000U)
        );
    }

    /* CPU load is null until measurements are valid */

    if (telemetry->cpu_load_valid)
    {
        if (telemetry->cpu_load_pct > 100U)
        {
            return false;
        }

        snprintf(
            cpu,
            sizeof(cpu),
            "%u",
            (unsigned int)telemetry->cpu_load_pct
        );
    }

    /* Serialize the complete telemetry message */

    int length = snprintf(
        buffer,
        buffer_size,

        "{\"v\":1,"
        "\"type\":\"result\","
        "\"run\":\"R%02lu\","
        "\"seq\":%lu,"
        "\"sample_index\":%lu,"
        "\"model\":\"%s\","
        "\"class\":\"%s\","
        "\"score\":%s,"
        "\"infer_us\":%lu,"
        "\"response_us\":%lu,"
        "\"deadline_us\":%lu,"
        "\"cpu_pct\":%s,"
        "\"miss\":%s,"
        "\"valid\":%s,"
        "\"mock\":%s,"
        "\"dropped\":%lu}\n",

        (unsigned long)telemetry->run_id,
        (unsigned long)telemetry->sequence,
        (unsigned long)telemetry->sample_index,

        ModelName(telemetry->model),

        ClassName(
            telemetry->inference_valid
            ? telemetry->classification
            : AC_CLASS_UNKNOWN
        ),

        score,

        (unsigned long)telemetry->inference_us,
        (unsigned long)telemetry->response_us,
        (unsigned long)telemetry->deadline_us,

        cpu,

        JsonBool(telemetry->deadline_missed),
        JsonBool(telemetry->inference_valid),
        JsonBool(telemetry->inference_is_mock),

        (unsigned long)telemetry->dropped_telemetry
    );

    /* Detect serialization failure or truncation */

    if ((length < 0) ||
        ((size_t)length >= buffer_size))
    {
        buffer[0] = '\0';
        return false;
    }

    return true;
}
