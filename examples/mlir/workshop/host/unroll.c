// Call the same dynamic reduction with every prefix, observing the instrumented loop.
#include <inttypes.h>
#include <stdio.h>

int32_t peak(int32_t *, int32_t *, int64_t, int64_t, int64_t,
             int32_t *, int32_t *, int64_t);

void peak_group(int64_t start, int64_t step) {
    printf(" %" PRId64 "/%" PRId64, start, step);
}

int main(void) {
    int32_t values[14] = {900};
    for (int n = 0; n <= 12; ++n) {
        if (n && scanf("%" SCNd32, &values[n]) != 1) return 2;
        values[n + 1] = 800;
        int32_t seed = 2;
        printf("%d", n);
        int32_t result = peak(values, values, 1, n, 1, &seed, &seed, 0);
        printf(" = %" PRId32 "\n", result);
    }
    return 0;
}
