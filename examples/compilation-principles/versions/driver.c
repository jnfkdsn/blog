/* Compile as a separate translation unit. No LTO. Keep the caller the same
   for the two schedules and the arbitrary-stride fallback. */
#include <stddef.h>

typedef int (*Kernel)(size_t, size_t, size_t, size_t, size_t,
                      const float *, const float *, float *, float *);

int repeat(Kernel fn, size_t times, size_t m, size_t n, const float *x,
           const float *b, float *y) {
    for (size_t k=0; k<times; ++k)
        if (fn(m, n, n, 1, 1, x, b, y, NULL)) return 1;
    return 0;
}

void init(float *x, float *b, size_t m, size_t n) {
    for (size_t i=0; i<m*n; ++i) x[i] = (int)(i%13)-6;
    for (size_t j=0; j<n; ++j) b[j] = (int)(j%9)-4;
}

/* Integer reference separate from the emitted floating point code. */
int correct(const float *y, size_t m, size_t n) {
    for (size_t i=0; i<m; ++i) {
        int high=-100;
        for (size_t j=0; j<n; ++j) {
            int score = (int)((i*n+j)%13)-6 + (int)(j%9)-4;
            if (score>high) high=score;
        }
        for (size_t j=0; j<n; ++j) {
            int score = (int)((i*n+j)%13)-6 + (int)(j%9)-4;
            if (y[i*n+j]!=score-high) return 0;
        }
    }
    return 1;
}
