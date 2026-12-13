
#ifndef ACOUSTIC_WORKLOAD_H
#define ACOUSTIC_WORKLOAD_H

#include <stdbool.h>

/* Initialize the DWT cycle counter */

bool AcousticWorkload_Init(void);

/* Execute periodic CPU interference */

void AcousticWorkload_Run(void);

#endif /* ACOUSTIC_WORKLOAD_H */
