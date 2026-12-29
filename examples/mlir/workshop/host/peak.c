// Public control experiment. The two versions differ only in write permission.
#include <inttypes.h>
#include <stdio.h>

// Flattened rank-one descriptor, then rank-zero descriptor, for LLVM/MLIR 20.1.8.
int32_t peak(int32_t *, int32_t *, int64_t, int64_t, int64_t,
             int32_t *, int32_t *, int64_t);

int main(void) {
    int32_t values[] = {900, -3, 12, 5, 800};
    for (int64_t n = 0; n <= 3; ++n) {
        int32_t seed = 2;
        int32_t result = peak(values, values, 1, n, 1, &seed, &seed, 0);
        printf("n=%" PRId64 " result=%" PRId32 " seed=%" PRId32 "\n", n, result, seed);
    }
    return 0;
}
