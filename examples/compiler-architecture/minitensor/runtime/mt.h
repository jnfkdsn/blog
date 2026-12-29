#ifndef MINITENSOR_H
#define MINITENSOR_H
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { MT_CPU = 1, MT_F32 = 1 };
typedef struct {
  float *data;
  uint64_t bytes;
  int32_t device, dtype;
  int64_t rank, size[2], stride[2];
} MtTensor;

enum { MT_OK, MT_COUNT, MT_TYPE, MT_SHAPE, MT_LAYOUT, MT_RANGE,
       MT_OVERLAP, MT_FP, MT_MEMORY };
const char *mt_graph_v1(void);
int mt_run_v1(const MtTensor *in, size_t nin, const MtTensor *out, size_t nout);

#ifdef __cplusplus
}
#endif
#endif
