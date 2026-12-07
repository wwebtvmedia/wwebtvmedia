/*
 * tests/m85_baremetal/test_m85.c — Dedicated bare-metal ARM Cortex-M85
 * (ARMv8.1-M Thumb-2) C test suite for Corstone-310 / MPS3 / EK-RA8D1.
 *
 * Compile with:
 *   arm-none-eabi-gcc -mcpu=cortex-m85 -mthumb -O2 -ffreestanding -nostdlib \
 *       -T tests/m85_baremetal/linker_m85.ld tests/m85_baremetal/test_m85.c -o test_m85.elf
 */

#include <stdint.h>

#define SRAM_TOP 0x20010000UL

void Reset_Handler(void);
void Default_Handler(void);

__attribute__((section(".isr_vector"), used))
const uint32_t vector_table[] = {
    (uint32_t)SRAM_TOP,
    (uint32_t)Reset_Handler,
    (uint32_t)Default_Handler, /* NMI */
    (uint32_t)Default_Handler, /* HardFault */
    (uint32_t)Default_Handler, /* MemManage */
    (uint32_t)Default_Handler, /* BusFault */
    (uint32_t)Default_Handler, /* UsageFault */
};

__attribute__((noinline))
static int32_t m85_gcd(int32_t a, int32_t b) {
    while (b != 0) {
        int32_t q = a / b;
        int32_t r = a - q * b;
        a = b;
        b = r;
    }
    return a;
}

__attribute__((noinline))
static int32_t m85_fact(int32_t n) {
    if (n <= 1) {
        return 1;
    }
    return n * m85_fact(n - 1);
}

__attribute__((noinline))
static int32_t m85_dot4(const int32_t *x, const int32_t *y) {
    int32_t acc = 0;
    for (int i = 0; i < 4; i++) {
        acc += x[i] * y[i];
    }
    return acc;
}

static int run_m85_tests(void) {
    if (m85_gcd(48, 18) != 6) return -1;
    if (m85_gcd(84, 30) != 6) return -2;
    if (m85_fact(6) != 720) return -3;

    const int32_t a[4] = {1, -2, 3, 4};
    const int32_t b[4] = {5, 6, -7, 8};
    if (m85_dot4(a, b) != (5 - 12 - 21 + 32)) return -4;

    volatile int32_t x = -42;
    volatile int32_t y = 6;
    if ((x / y) != -7) return -5;

    return 0;
}

void Reset_Handler(void) {
    int status = run_m85_tests();
    if (status == 0) {
        __asm volatile ("mov r0, #0\n\tbkpt #0");
    } else {
        __asm volatile ("mov r0, %0\n\tbkpt #1" :: "r"(status));
    }
    while (1) {
    }
}

void Default_Handler(void) {
    __asm volatile ("bkpt #2");
    while (1) {
    }
}
