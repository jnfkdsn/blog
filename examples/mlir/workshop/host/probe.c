// Deliberately faulty ABI probe. It does not implement a .toy function.
#include <stdint.h>
int32_t outside(int32_t);

int32_t ws_scalar(int32_t flag, int32_t x, int32_t *out) {
    outside(x);
    if (flag)
        *out = -177;  // Bug: touched the caller's slot on failure.
    return 1;
}
