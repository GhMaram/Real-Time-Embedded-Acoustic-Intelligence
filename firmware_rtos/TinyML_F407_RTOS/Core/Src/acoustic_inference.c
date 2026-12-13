
#include "acoustic_inference.h"
#include "cmsis_os2.h"
#include <stddef.h>

/* ==================================================
 * Temporary mock inference backend
 * ================================================== */

static bool inference_initialized = false;

/* Model configuration label.
 * No actual neural network is executed yet.
 */

static const AcousticModel_t active_model =
    AC_MODEL_INT8;

/* ==================================================
 * Backend initialization
 * ================================================== */

bool AcousticInference_Init(void)
{
    inference_initialized = true;

    return true;
}

/* ==================================================
 * Get configured model
 * ================================================== */

AcousticModel_t AcousticInference_GetModel(void)
{
    return active_model;
}

/* ==================================================
 * Execute deterministic mock inference
 * ================================================== */

bool AcousticInference_Run(
    uint32_t sample_index,
    float *anomaly_score,
    AcousticClass_t *classification)
{
    if ((!inference_initialized) ||
        (anomaly_score == NULL) ||
        (classification == NULL))
    {
        return false;
    }

    /* Simulated processing delay.
     * This is NOT actual AI execution time
     * or CPU workload.
     */

    if (osDelay(5U) != osOK)
    {
        return false;
    }

    /* Generate deterministic test results */

    if ((sample_index % 5U) == 4U)
    {
        *anomaly_score = 0.85f;
        *classification = AC_CLASS_ANOMALY;
    }
    else
    {
        *anomaly_score = 0.10f;
        *classification = AC_CLASS_NORMAL;
    }

    return true;
}
