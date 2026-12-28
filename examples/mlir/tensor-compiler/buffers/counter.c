// Linux test fixture. Observe only malloc/free references from the objects
// linked into this one DSO, in a single thread, with at most 32 live buffers.
#include <assert.h>
#include <stddef.h>
#include <stdlib.h>

void *__real_malloc(size_t size);
void __real_free(void *p);

static void *slots[32];
static int total, live, peak;

int outstanding(void) { return live; }
int allocated(void) { return total; }
int maximum(void) { return peak; }
int owns(void *p) {
  for (int i = 0; i < 32; ++i)
    if (p && slots[i] == p) return 1;
  return 0;
}
void reset_counts(void) {
  assert(live == 0);
  peak = total = 0;
}
void *__wrap_malloc(size_t size) {
  void *p = __real_malloc(size);
  assert(p && live < 32);
  int i = 0;
  while (slots[i]) ++i;
  slots[i] = p;
  ++total;
  if (++live > peak) peak = live;
  return p;
}
void __wrap_free(void *p) {
  assert(owns(p));
  int i = 0;
  while (slots[i] != p) ++i;
  slots[i] = NULL;
  --live;
  __real_free(p);
}
void release(void *allocated_base) { __wrap_free(allocated_base); }
