#include <stdint.h>
typedef int64_t I;
typedef struct { I p, total; } Snapshot;
int trace(I i, I s, I n, const unsigned char *tags,
          void (*emit)(I), I force, Snapshot *out) {
  while (i < n) {
    I p = i + 1;
    if (tags[i] != 'A' || i == force) {
      out->p = p;
      out->total = s;
      return 1;
    }
    emit(i);
    I k = 2 * i + 1;
    s += k;
    i = p;
  }
  out->p = n;
  out->total = s;
  return 0;
}
