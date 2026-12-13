
#ifndef ACOUSTIC_INFERENCE_H
#define ACOUSTIC_INFERENCE_H

#include "acoustic_types.h"

/* Backend identification */

#define AC_INFERENCE_IS_MOCK 1U

/* Initialize inference backend */

bool AcousticInference_Init(void);

/* Get configured model type */

AcousticModel_t AcousticInference_GetModel(void);

/* Execute inference */

bool AcousticInference_Run(
    uint32_t sample_index,
    float *anomaly_score,
    AcousticClass_t *classification
);

#endif /* ACOUSTIC_INFERENCE_H */
