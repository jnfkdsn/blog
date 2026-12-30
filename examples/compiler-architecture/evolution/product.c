/* Static shape. Input X[M,K], W[K,N], stored right columns V[H,reduction].
   No overlapping buffers. K and reduction coordinates always increase. */
#include <stddef.h>
#define AT(i,j) (COL ? (j)*M+(i) : (i)*N+(j))
#define WAT(k,j) (PACK ? packed[(j)*K+(k)] : w[(k)*N+(j)])

void apply(const float *restrict x, const float *restrict w, const float *restrict v,
           float *restrict packed, float *restrict c, float *restrict y) {
  if (PACK)
    for (int k=0;k<K;k++)
      for (int j=0;j<N;j++)
        packed[j*K+k] = w[k*N+j];
  for (int i=0;i<M;i++) {
    int j=0;
    if (FOUR)
      for (;j+3<N;j+=4) {
        float acc[4]={0};
        for (int k=0;k<K;k++)
          for (int l=0;l<4;l++)
            acc[l] += x[i*K+k] * WAT(k,j+l);
        for (int l=0;l<4;l++)
          c[AT(i,j+l)] = acc[l];
      }
    for (;j<N;j++) {
      float a=0;
      for (int k=0;k<K;k++)
        a += x[i*K+k] * WAT(k,j);
      c[AT(i,j)] = a;
    }
  }
  const int rows = TRANS ? N : M, width = TRANS ? M : N;
  for (int i=0;i<rows;i++)
    for (int h=0;h<H;h++) {
      float a=0;
      for (int k=0;k<width;k++)
        a += (TRANS ? c[AT(k,i)] : c[AT(i,k)]) * v[h*width+k];
      y[i*H+h] = a;
    }
}
