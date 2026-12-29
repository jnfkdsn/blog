// No loop or source code here. A faulty caller contract for learning to read the report.
#include <stdint.h>
int32_t ws_array(int32_t *a, int64_t a_start, int64_t a_len,
                 int32_t *b, int64_t b_start, int64_t b_len,
                 int32_t n, int32_t *out) {
    (void)a; (void)a_start; (void)a_len; (void)n;
    *out = 0;
    if (b_len > 0) b[b_start + b_len - 1] = 0;
    return 0;
}
