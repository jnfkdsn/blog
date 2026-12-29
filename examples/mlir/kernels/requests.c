// Single-threaded lab. Only unresolved malloc references in the linked objects.
// These are requested bytes, not live bytes or an allocator's reservation.
#include <stddef.h>
#include <stdlib.h>

void *__real_malloc(size_t n);
static size_t count, sizes[16];

void *__wrap_malloc(size_t n) {
  if (count >= 16) abort();
  sizes[count++] = n;
  return __real_malloc(n);
}
void begin_call(void) { count = 0; }
size_t requests(void) { return count; }
size_t requested(size_t i) { return sizes[i]; }
