/* A single row. Precondition: n > 0, keep <= n, nonoverlapping buffers of
   n floats, t either separate or NULL. Small integer-valued FP32 inputs.
   Return source-level counts, not instruction or memory traffic measurements. */
#include <stddef.h>

size_t center(size_t n, size_t keep, const float *x, const float *b,
              float *y, float *t) {
    float *saved = t ? t : y;
    float high = 0;
    size_t additions = 0;
    for (size_t j = 0; j < n; ++j) {
        float v = x[j] + b[j];
        ++additions;
        if (j == 0 || v > high) high = v;
        if (j < keep) saved[j] = v;
    }
    for (size_t j = 0; j < n; ++j) {
        float v;
        if (j < keep) {
            v = saved[j];
        } else {
            v = x[j] + b[j];
            ++additions;
            if (t) t[j] = v;
        }
        y[j] = v - high;
    }
    return additions;
}
