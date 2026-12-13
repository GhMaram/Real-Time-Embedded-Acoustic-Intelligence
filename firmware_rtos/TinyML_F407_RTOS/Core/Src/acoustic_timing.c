#include "acoustic_timing.h"
#include "main.h"
#include "FreeRTOS.h"
#include "task.h"
#include <stddef.h>

#define AC_RUNTIME_HZ 100000U

/* DWT is enabled once by AcousticWorkload_Init(). */
uint32_t AcousticTiming_Now(void)
{
    return DWT->CYCCNT;
}

uint32_t AcousticTiming_ElapsedUs(uint32_t start, uint32_t end)
{
    uint32_t cycles = end - start;
    return (uint32_t)(((uint64_t)cycles * 1000000ULL) / SystemCoreClock);
}

/* TIM2 is reserved exclusively for FreeRTOS runtime statistics.
 * Called by the kernel before the scheduler starts. No interrupt required. */
void AcousticTiming_RuntimeStart(void)
{
    uint32_t timer_hz = HAL_RCC_GetPCLK1Freq();
    if ((RCC->CFGR & RCC_CFGR_PPRE1) != 0U)
    {
        timer_hz *= 2U;
    }
    uint32_t divider = timer_hz / AC_RUNTIME_HZ;
    if ((divider == 0U) || (divider > 65536U) ||
        ((timer_hz % AC_RUNTIME_HZ) != 0U))
    {
        Error_Handler();
    }
    __HAL_RCC_TIM2_CLK_ENABLE();
    TIM2->CR1 = 0U;
    TIM2->DIER = 0U;
    TIM2->PSC = divider - 1U;
    TIM2->ARR = UINT32_MAX;
    TIM2->EGR = TIM_EGR_UG;
    TIM2->SR = 0U;
    TIM2->CNT = 0U;
    TIM2->CR1 = TIM_CR1_CEN;
}

uint32_t AcousticTiming_RuntimeNow(void)
{
    return TIM2->CNT;
}

/* Called exclusively by InferenceTask. First sample establishes baseline.
 * Runtime stats attribute interrupt time to the interrupted task. */
bool AcousticTiming_CpuLoad(uint8_t *pct)
{
    static bool have_baseline = false;
    static uint32_t previous_total = 0U;
    static uint32_t previous_idle = 0U;
    if (pct == NULL) { return false; }
    *pct = 0U;
    uint32_t total;
    uint32_t idle;
    taskENTER_CRITICAL();
    total = AcousticTiming_RuntimeNow();
    idle = ulTaskGetIdleRunTimeCounter();
    taskEXIT_CRITICAL();
    bool valid = false;
    /* Kernel V10.3.1 can lose accounting at runtime timer rollover.
     * The one-shot experiments are limited to well below the wrap period. */
    if (have_baseline && total > previous_total && idle >= previous_idle)
    {
        uint32_t dt = total - previous_total;
        uint32_t di = idle - previous_idle;
        if (di <= dt)
        {
            *pct = (uint8_t)(((uint64_t)(dt - di) * 100ULL + dt/2U) / dt);
            valid = true;
        }
    }
    previous_total = total;
    previous_idle = idle;
    have_baseline = true;
    return valid;
}
