/* Single-threaded teaching host. Clear once per entry, never per nested call. */
#include <stdint.h>
#include <stdlib.h>

int32_t toy_error, bad_alignment;
static int32_t events[4096];
static int count;

void reset_host(void) { toy_error = bad_alignment = count = 0; }
int error_code(void) { return toy_error; }
int aligned(void) { return !bad_alignment; }
int n_events(void) { return count; }
int32_t event_at(int i) {
    if (i < 0 || i >= count) abort();
    return events[i];
}

int32_t record(int32_t x) {
    if (count == 4096) abort();
    events[count++] = x;
    return x;
}
