#include <stdbool.h>
#include <stdint.h>

extern void change(int32_t *p);

int32_t local(bool c, int32_t x) {
    if (c) x = 7;
    return x;
}

int32_t address_taken(bool c, int32_t x) {
    if (c) change(&x);
    return x;
}

int32_t observed(int32_t x) {
    volatile int32_t y = x;
    return y;
}
