/*
 * rv64_board_runner.c — Native RV64IM binary runner for RISC-V Linux SBCs
 * (StarFive VisionFive 2, Milk-V Duo, Sipeed LicheeRV Nano, Kendryte K230, HiFive).
 *
 * Compile on target board (or cross-compile):
 *   riscv64-linux-gnu-gcc -O2 -Wall -o rv64_board_runner scripts/rv64_board_runner.c
 *
 * Usage:
 *   ./rv64_board_runner <kernel.bin> [a0] [a1] [iters]
 */

#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

typedef long (*rv64_kernel_fn)(long, long);

static sigjmp_buf g_trap_jmp;
static volatile sig_atomic_t g_trap_sig = 0;

static void trap_handler(int sig) {
    g_trap_sig = sig;
    siglongjmp(g_trap_jmp, 1);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <kernel.bin> [a0] [a1] [iters]\n", argv[0]);
        return 1;
    }

    const char *path = argv[1];
    long a0 = (argc >= 3) ? strtol(argv[2], NULL, 0) : 0;
    long a1 = (argc >= 4) ? strtol(argv[3], NULL, 0) : 0;
    long iters = (argc >= 5) ? strtol(argv[4], NULL, 0) : 1;
    if (iters < 1) {
        iters = 1;
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Failed to open '%s': %s\n", path, strerror(errno));
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 1;
    }
    long size = ftell(fp);
    rewind(fp);

    if (size <= 0 || (size % 4) != 0 || size > (64 * 1024)) {
        fprintf(stderr, "Invalid RV64IM binary size (%ld bytes; must be 4-byte aligned, <= 64 KB)\n", size);
        fclose(fp);
        return 1;
    }

    void *arena = mmap(NULL, (size_t)size, PROT_READ | PROT_WRITE | PROT_EXEC,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (arena == MAP_FAILED) {
        fprintf(stderr, "mmap(RWX) failed: %s\n", strerror(errno));
        fclose(fp);
        return 1;
    }

    if (fread(arena, 1, (size_t)size, fp) != (size_t)size) {
        fprintf(stderr, "Failed to read '%s'\n", path);
        munmap(arena, (size_t)size);
        fclose(fp);
        return 1;
    }
    fclose(fp);

    __builtin___clear_cache((char *)arena, (char *)arena + size);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = trap_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);

    if (sigsetjmp(g_trap_jmp, 1) != 0) {
        fprintf(stderr, "Kernel trapped with signal %d\n", (int)g_trap_sig);
        munmap(arena, (size_t)size);
        return 2;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rv64_kernel_fn fn = (rv64_kernel_fn)arena;
    long result = 0;
    for (long i = 0; i < iters; i++) {
        result = fn(a0, a1);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    long long ns = (long long)(t1.tv_sec - t0.tv_sec) * 1000000000LL +
                   (long long)(t1.tv_nsec - t0.tv_nsec);

    printf("a0=%ld (0x%lx) | size=%ld B | iters=%ld | elapsed=%lld ns (%.1f ns/iter)\n",
           result, (unsigned long)result, size, iters, ns, (double)ns / (double)iters);

    munmap(arena, (size_t)size);
    return 0;
}
