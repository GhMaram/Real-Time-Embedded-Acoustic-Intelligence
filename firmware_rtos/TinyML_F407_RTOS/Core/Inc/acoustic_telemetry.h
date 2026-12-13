#ifndef ACOUSTIC_TELEMETRY_H
#define ACOUSTIC_TELEMETRY_H

#include "acoustic_types.h"
#include <stddef.h>

/* Maximum NDJSON message size */

#define AC_TELEMETRY_BUFFER_SIZE 512U

/* Convert telemetry into an NDJSON message */

bool AcousticTelemetry_Format(
    const Telemetry_t *telemetry,
    char *buffer,
    size_t buffer_size
);

#endif /* ACOUSTIC_TELEMETRY_H */
