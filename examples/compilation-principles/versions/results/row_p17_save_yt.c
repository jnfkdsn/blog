#include <stddef.h>
int row_p17_save_yt(size_t m, size_t n, size_t rs, size_t cs, size_t bs,
        const float *restrict x, const float *restrict b,
        float *restrict y, float *restrict t) {
    if (n != 17 || rs != n || cs != 1 || bs != 1) return 1;
    for (size_t i = 0; i < m; ++i) {
        size_t p = i*17;
        float high = 0;
        for (size_t j = 0; j < 17; ++j) {
            float v = x[i*17+j] + b[j];
            t[p+j] = v;
            if (j == 0 || v > high) high = v;
        }
        for (size_t j = 0; j < 17; ++j) {
            float v = t[p+j];
            y[p+j] = v - high;
        }
    }
    return 0;
}
