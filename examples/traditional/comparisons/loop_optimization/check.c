// Build with add1.c and bias.c. Use ordinary IEEE binary32 arithmetic.
#include <assert.h>
#include <float.h>
#include <stdio.h>

void add1(int *y, const int *x, int n);
void add_bias(int *y, const int *x, const int *p, int n);
void add_bias_separate(int *restrict y, const int *x, const int *p, int n);

static void add1_by4(int *y,
                     const int *x,
                     int n) {
    int i = 0;
    for (; n - i >= 4; i += 4) {
        y[i]     = x[i]     + 1;
        y[i + 1] = x[i + 1] + 1;
        y[i + 2] = x[i + 2] + 1;
        y[i + 3] = x[i + 3] + 1;
    }
    for (; i < n; ++i)
        y[i] = x[i] + 1;
}

static void check_add1(void) {
    int a[] = {10, 20, 30, 40, 50};
    int b[] = {10, 20, 30, 40, 50};
    add1(a + 1, a, 4);

    // Deliberately different semantics: read all four before any write.
    int snapshot[] = {b[0], b[1], b[2], b[3]};
    for (int i = 0; i < 4; ++i)
        b[i + 1] = snapshot[i] + 1;
    printf("sequential    %d %d %d %d %d\n", a[0], a[1], a[2], a[3], a[4]);
    printf("snapshot      %d %d %d %d %d\n", b[0], b[1], b[2], b[3], b[4]);
    assert(a[2] == 12 && b[2] == 21);

    // Reverse the shift. Each old value is read before the next iteration overwrites it.
    int left[] = {10, 20, 30, 40, 50};
    int old[] = {left[1], left[2], left[3], left[4]};
    add1(left, left + 1, 4);
    for (int i = 0; i < 4; ++i)
        assert(left[i] == old[i] + 1);
    assert(left[4] == 50);
    printf("reverse       %d %d %d %d %d\n", left[0], left[1], left[2], left[3], left[4]);

    // Two writes to each destination. The last writer matters.
    int out[2], reversed[2];
    for (int i = 0; i < 4; ++i)
        out[i / 2] = snapshot[i];
    for (int i = 3; i >= 0; --i)
        reversed[i / 2] = snapshot[i];
    assert(out[0] == 20 && out[1] == 40);
    assert(reversed[0] == 10 && reversed[1] == 30);

    // Cover disjoint, identical and partially overlapping ranges in both directions.
    for (int n = 0; n <= 32; ++n) {
        for (int d = -32; d <= 32; ++d) {
            int ref[96], original[96], unrolled[96];
            for (int i = 0; i < 96; ++i)
                ref[i] = original[i] = unrolled[i] = 10 * i;
            for (int i = 0; i < n; ++i)
                ref[32 + d + i] = ref[32 + i] + 1;
            add1(original + 32 + d, original + 32, n);
            add1_by4(unrolled + 32 + d, unrolled + 32, n);
            for (int i = 0; i < 96; ++i)
                assert(ref[i] == original[i] && ref[i] == unrolled[i]);
        }
    }
}

static void check_bias(void) {
    int x[] = {10, 20};
    int y[] = {1, 0};
    int z[] = {1, 0};
    int saved = y[0];
    add_bias(y, x, y, 2);
    add_bias_separate(z, x, &saved, 2);
    printf("live / saved  %d / %d\n", y[1], z[1]);
    assert(y[0] == 11 && y[1] == 31 && z[0] == 11 && z[1] == 21);
    add_bias(NULL, NULL, NULL, 0);
    add_bias_separate(NULL, NULL, NULL, 0);
}

static void check_order(void) {
    int a[3][3], b[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            a[i][j] = b[i][j] = 100 * i + j;

    for (int i = 1; i <= 2; ++i)
        for (int j = 0; j <= 1; ++j)
            a[i][j] = a[i - 1][j + 1] + 1;
    for (int j = 0; j <= 1; ++j)
        for (int i = 1; i <= 2; ++i)
            b[i][j] = b[i - 1][j + 1] + 1;
    printf("A[2][0]       %d / %d\n", a[2][0], b[2][0]);
    assert(a[2][0] == 4 && b[2][0] == 102);

    _Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24, "binary32 required");
    const float m[2][2] = {{16777216, 1}, {-16777216, 1}};
    volatile float rows = 0, cols = 0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            rows += m[i][j];
            cols += m[j][i];
        }
    printf("FP32 sums     %.0f / %.0f\n", rows, cols);
    assert(rows == 1 && cols == 2);
}

static int min(int a, int b) { return a < b ? a : b; }

static void check_tiles(int bn) {
    enum { M = 5, N = 7, K = 3, BM = 2, BK = 2 };
    int a[M][K], b[K][N], c[M][N] = {0};
    int next_k[M][N] = {0}, count = 0;
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k)
            a[i][k] = i + k + 1;
    for (int k = 0; k < K; ++k)
        for (int j = 0; j < N; ++j)
            b[k][j] = 2 * k + j + 1;

    for (int ii = 0; ii < M; ii += BM)
        for (int jj = 0; jj < N; jj += bn)
            for (int kk = 0; kk < K; kk += BK)
                for (int i = ii; i < min(ii + BM, M); ++i)
                    for (int k = kk; k < min(kk + BK, K); ++k)
                        for (int j = jj; j < min(jj + bn, N); ++j) {
                            assert(next_k[i][j] == k);
                            next_k[i][j]++;
                            c[i][j] += a[i][k] * b[k][j];
                            if (i == 4 && j == 6 && k == 1)
                                assert(c[i][j] == 89);
                            ++count;
                        }

    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            int ref = 0;
            for (int k = 0; k < K; ++k)
                ref += a[i][k] * b[k][j];
            assert(next_k[i][j] == K && c[i][j] == ref);
        }
    assert(count == 105 && c[4][6] == 166);
    printf("BN=%d  MACs / C[4][6]  %d / %d\n", bn, count, c[4][6]);
}

int main(void) {
    check_add1();
    check_bias();
    check_order();
    check_tiles(3);
    check_tiles(4);
    return 0;
}
