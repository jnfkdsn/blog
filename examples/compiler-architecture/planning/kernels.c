#include <string.h>

#ifndef LANES
#define LANES 1
#endif
#if LANES > 1
typedef float Pack __attribute__((vector_size(LANES * sizeof(float))));
#endif

// H and W are read-only. The destination cannot overlap either matrix.
int project(int m, int n, const float *h, const float *w, float *p) {
    int packs = 0;
    for (int i = 0; i < m; ++i) {
        int j = 0;
#if LANES > 1
        for (; j + LANES <= n; j += LANES) {
            Pack acc = {0};
            for (int k = 0; k < n; ++k) {
                Pack rhs;
                memcpy(&rhs, w + k*n + j, sizeof rhs);
                acc = acc + h[i*n + k] * rhs;
            }
            memcpy(p + i*n + j, &acc, sizeof acc);
            ++packs;
        }
#endif
        for (; j < n; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < n; ++k)
                acc = acc + h[i*n + k] * w[k*n + j];
            p[i*n + j] = acc;
        }
    }
    return packs;
}

// A post call permits q == h. A join call permits r == p.
// No partial overlaps and no writes through the bias pointer.
void post(int m, int n, const float *h, const float *bias, float *q) {
    for (int i = 0; i < m*n; ++i) {
        float z = h[i] + bias[i%n];
        q[i] = z < 0.0f ? 0.0f : z;
    }
}
void join(int m, int n, const float *p, const float *q, float *r) {
    for (int i = 0; i < m*n; ++i)
        r[i] = p[i] + q[i];
}

// A different interface. No P result. Read Q in place and replace it with R.
// qr must be independent of h and w. Only offered by the scalar library.
#if LANES == 1
void project_join(int m, int n, const float *h, const float *w, float *qr) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < n; ++k)
                acc = acc + h[i*n + k] * w[k*n + j];
            qr[i*n + j] = acc + qr[i*n + j];
        }
}
#endif
