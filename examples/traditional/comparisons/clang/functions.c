#include <stdbool.h>
#include <stdint.h>
extern int32_t outside(int32_t v);

int32_t shadow(bool c, int32_t x) {
    if (c) {
        int32_t x = 7;
        outside(x);
    }
    return x;
}

int32_t update(bool c, int32_t x) {
    if (c) {
        x = 7;
        outside(x);
    }
    return x;
}

/* The following examples use inputs for which the additions fit in int32_t. */
int32_t choose(bool c, int32_t x) {
    if (c) x = x + 1;
    return x;
}

int32_t early(bool c, int32_t x) {
    if (c) return x;
    return outside(x);
}

int32_t both(bool c, int32_t x) {
    if (c) return x;
    else return outside(x);
}

int32_t guarded(bool c, int32_t x) {
    if (c && outside(x) > 0) return 1;
    return 0;
}

int32_t repeat(int32_t n, int32_t x) {
    int32_t i = 0;
    while (i < n) {
        x = x + 1;
        i = i + 1;
    }
    return x;
}
