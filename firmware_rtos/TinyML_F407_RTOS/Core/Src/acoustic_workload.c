
#include "acoustic_workload.h"
#include "acoustic_experiment.h"
#include "cmsis_os2.h"
#include "main.h"

/* ==================================================
 * Workload diagnostic variables
 * ================================================== */

static volatile uint32_t workload_iterations = 0U;
static volatile uint32_t workload_resyncs = 0U;

static volatile uint32_t workload_target_cycles = 0U;
static volatile uint32_t workload_last_cycles = 0U;
static volatile uint32_t workload_max_cycles = 0U;

static volatile uint8_t workload_active_pct = 0U;

/* ==================================================
 * Initialize DWT cycle counter
 * Called once before starting the scheduler
 * ================================================== */

bool AcousticWorkload_Init(void)
{
    /* Enable trace functionality */

    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;

    /* Initialize and enable cycle counter */

    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

    __DSB();
    __ISB();

    /* Verify that the counter is operational */

    uint32_t before = DWT->CYCCNT;

    for (uint32_t i = 0U; i < 32U; i++)
    {
        __NOP();
    }

    return (DWT->CYCCNT != before);
}

/* ==================================================
 * Generate controlled CPU interference
 * ================================================== */

static uint32_t BusyWaitCycles(uint32_t cycles)
{
    if (cycles == 0U)
    {
        return 0U;
    }

    uint32_t start = DWT->CYCCNT;

    while ((uint32_t)(DWT->CYCCNT - start) < cycles)
    {
        __NOP();
    }

    return (uint32_t)(DWT->CYCCNT - start);
}

/* ==================================================
 * Periodic workload task
 * ================================================== */

void AcousticWorkload_Run(void)
{
    const uint32_t period_ticks =
        (AC_WORKLOAD_PERIOD_MS *
         osKernelGetTickFreq()) / 1000U;

    const uint32_t period_cycles = (uint32_t)(
        ((uint64_t)SystemCoreClock *
         AC_WORKLOAD_PERIOD_MS) / 1000ULL
    );

    if ((period_ticks == 0U) ||
        (period_cycles == 0U))
    {
        AcousticExperiment_Fail();
        return;
    }

    uint32_t next_release = osKernelGetTickCount();

    for (;;)
    {
        ExperimentSnapshot_t snapshot;

        AcousticExperiment_GetSnapshot(&snapshot);

        uint8_t load = 0U;

        /* Generate interference during an experiment */

        if (snapshot.state == AC_STATE_RUNNING)
        {
            load = snapshot.config.workload_pct;
        }

        workload_active_pct = load;

        /* Calculate the required busy cycles */

        workload_target_cycles = (uint32_t)(
            ((uint64_t)period_cycles * load) / 100ULL
        );

        /* Execute controlled workload */

        workload_last_cycles =
            BusyWaitCycles(workload_target_cycles);

        if (workload_last_cycles > workload_max_cycles)
        {
            workload_max_cycles = workload_last_cycles;
        }

        if (snapshot.state == AC_STATE_RUNNING)
        {
            workload_iterations++;
        }

        /* Maintain an absolute periodic schedule */

        next_release += period_ticks;

        if (osDelayUntil(next_release) != osOK)
        {
            workload_resyncs++;

            osDelay(period_ticks);

            next_release = osKernelGetTickCount();
        }
    }
}
