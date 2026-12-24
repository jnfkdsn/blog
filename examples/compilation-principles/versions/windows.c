/* Unit-stride inputs. One call asks for q windows, width 17.
   The caller has space for q*17 results, and n scratch floats for packed. */
#include <stddef.h>
#include <string.h>
#define W 17

void direct(size_t n, size_t k, const float *l, const float *r,
            const size_t *a, size_t q, float *out, float *scratch) {
    for (size_t i=0; i<q; ++i) {
        for (size_t d=0; d<W; ++d) {
            size_t j=a[i]+d;
            out[i*W+d]=j<k ? l[j] : r[j-k];
        }
    }
}

void packed(size_t n, size_t k, const float *l, const float *r,
            const size_t *a, size_t q, float *out, float *scratch) {
    memcpy(scratch,l,k*sizeof(float));
    memcpy(scratch+k,r,(n-k)*sizeof(float));
    for (size_t i=0; i<q; ++i)
        memcpy(out+i*W,scratch+a[i],W*sizeof(float));
}

typedef void (*Window)(size_t, size_t, const float *, const float *,
                       const size_t *, size_t, float *, float *);
void batch(Window fn, size_t times, size_t n, size_t k, const float *l,
           const float *r, const size_t *a, size_t q, float *out, float *scratch) {
    for (size_t i=0; i<times; ++i) fn(n,k,l,r,a,q,out,scratch);
}
