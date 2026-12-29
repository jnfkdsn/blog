// Laboratory rebuild only. Record successful requests of the checked entry,
// not allocations by Python, the loader or the C library.
#include <stdlib.h>

static _Thread_local size_t count, bytes;
static void *record(size_t n) {
  void *p = malloc(n);
  if (p) {
    ++count;
    bytes += n;
  }
  return p;
}
#define malloc record
#include "checked.c"
#undef malloc

void probe_reset(void) { count = bytes = 0; }
size_t probe_count(void) { return count; }
size_t probe_bytes(void) { return bytes; }
