#include <stdint.h>

// A test invocation with more than 64 events is rejected by observe().
static int count;
static int32_t events[64];
int32_t outside(int32_t x) {
    if (count < 64)
        events[count++] = x;
    else
        count = 65;
    return x;
}
void reset(void) { count = 0; }
int calls(void) { return count; }
int32_t argument(int index) {
    return index >= 0 && index < count && index < 64 ? events[index] : 0;
}
