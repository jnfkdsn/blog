/* Synchronous CPU entry. Lengths, offsets and strides count floats.
   The caller owns all arrays, supplies disjoint inputs, true capacities and
   separate writable packed outputs disjoint from each other and both inputs.
   Inputs contain integers in [-8,8] represented as FP32. */
#include <stddef.h>

typedef struct {
    const float *base;
    size_t capacity, m, n, offset, row, col;
} Table;

size_t center(size_t, size_t, const float *, const float *, float *, float *);

/* No unchecked multiplication or addition before the bounds test. */
static int fits(Table a) {
    if (!a.m || !a.n) return 1;
    if (!a.base || a.offset >= a.capacity) return 0;
    size_t room = a.capacity - 1 - a.offset;
    if (a.row && a.m - 1 > room / a.row) return 0;
    room -= (a.m - 1) * a.row;
    return !a.col || a.n - 1 <= room / a.col;
}

int evaluate(Table x, Table b, float *y, float *t, size_t output_capacity) {
    if (!x.n || b.m != 1 || b.n != x.n) return 1;
    if (!fits(x) || !fits(b)) return 2;
    if (x.m > output_capacity / x.n || (x.m && !y)) return 3;

    for (size_t i = 0; i < x.m; ++i) {
        const float *src = x.base + (x.offset + i*x.row);
        const float *bias = b.base + b.offset;
        float *dst = y + i*x.n;
        float *scores = t ? t + i*x.n : NULL;
        if (x.col == 1 && b.col == 1) {
            /* Use the chapter 12 row program with keep == n. */
            center(x.n, x.n, src, bias, dst, scores);
            continue;
        }
        float *saved = scores ? scores : dst;
        float high = 0;
        for (size_t j = 0; j < x.n; ++j) {
            float v = src[j*x.col] + bias[j*b.col];
            saved[j] = v;
            if (!j || v > high) high = v;
        }
        for (size_t j = 0; j < x.n; ++j) dst[j] = saved[j] - high;
    }
    return 0;
}
