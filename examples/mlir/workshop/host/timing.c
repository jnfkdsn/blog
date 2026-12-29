// Only for calls that succeed, have no events and have disjoint input and output.
// The same hot buffers are reused. Allocation, checking and I/O stay outside timing.
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef PEAK
int32_t peak(int32_t *, int32_t *, int64_t, int64_t, int64_t,
             int32_t *, int32_t *, int64_t);
#else
int32_t ws_array(int32_t *, int64_t, int64_t, int32_t *, int64_t, int64_t,
                 int32_t, int32_t *);
// Permit a dormant diagnostic routine in the object, never a call in a timed path.
void ws_path(int32_t id) {
    fprintf(stderr, "unexpected ws_path(%" PRId32 ") in unmarked object\n", id);
    exit(1);
}
#endif
int calls(void);

static int64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(2);
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(void) {
    int n, repeat;
    int32_t answer;
    if (scanf("%d%d%" SCNd32, &n, &repeat, &answer) != 3 ||
        n <= 0 || n > 65536 || repeat <= 0 || repeat > 1000000) return 2;
    const size_t bytes = (n + 4) * sizeof(int32_t);
    int32_t *a = malloc(bytes), *b = malloc(bytes);
    int32_t *original = malloc(bytes), *expected = malloc(bytes);
    if (!a || !b || !original || !expected) return 2;
    for (int i = 0; i < n + 4; i++)
        if (scanf("%" SCNd32 "%" SCNd32, original + i, expected + i) != 2) return 2;
    memcpy(a, original, bytes);
    memcpy(b, original, bytes);
    // First call, warm-up, timed batch. Use the same complete entry each time.
    const int sizes[] = {1, 32, repeat};
    for (int pass = 0; pass < 3; ++pass) {
        int32_t out = 0;
        int bad = 0;
        int64_t start = now();
        for (int k = 0; k < sizes[pass]; k++) {
#ifdef PEAK
            int32_t seed = 2;
            out = peak(a, a, 1, n, 1, &seed, &seed, 0);
#else
            out = -177;
            bad |= ws_array(a, 1, n, b, 2, n + 1, n, &out);
#endif
            bad |= out != answer;
        }
        int64_t ns = now() - start;
        if (bad || calls() || memcmp(a, original, bytes) || memcmp(b, expected, bytes)) {
            fprintf(stderr, "pass %d: result, status, event or storage mismatch\n", pass);
            return 1;
        }
        if (pass == 2) printf("%" PRId64 "\n", ns);
    }
    free(a);
    free(b);
    free(original);
    free(expected);
    return 0;
}
