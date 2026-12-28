// Single-thread trace of calls from the linked i32 matrix examples only.
#include <assert.h>
#include <stdint.h>

typedef struct {
  int32_t *base, *data;
  int64_t offset, sizes[2], strides[2];
} Matrix;
typedef struct { int64_t rank; Matrix *matrix; } Unranked;
extern void __real_memrefCopy(int64_t, Unranked *, Unranked *);

static int recording, used;
static int64_t events[64][4];
void start_trace(void) { recording = 1; used = 0; }
int end_trace(void) { recording = 0; return used; }
int64_t event(int index, int column) {
  assert(index >= 0 && index < used && column >= 0 && column < 4);
  return events[index][column];
}

void __wrap_memrefCopy(int64_t size, Unranked *src, Unranked *dst) {
  if (recording) {
    assert(size == 4 && src->rank == 2 && dst->rank == 2 && used < 64);
    Matrix *a = src->matrix, *b = dst->matrix;
    int64_t *row = events[used++];
    row[0] = a->offset;
    row[1] = a->sizes[0];
    row[2] = a->sizes[1];
    row[3] = 1;
    assert(row[1] == b->sizes[0] && row[2] == b->sizes[1]);
    for (int64_t i = 0; i < row[1]; ++i)
      for (int64_t j = 0; j < row[2]; ++j)
        if (a->data[row[0] + i * a->strides[0] + j * a->strides[1]] != 5)
          row[3] = 0;
  }
  __real_memrefCopy(size, src, dst);
}
