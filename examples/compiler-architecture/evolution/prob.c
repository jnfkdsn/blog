/* Trusted callers pass distinct contiguous arrays with finite values.
   Each dimension is in [1,8]. The result is in row order in both versions. */
#include <math.h>
#include <stddef.h>
static int valid(int m,int n) {return m>=1 && m<=8 && n>=1 && n<=8;}

static void row(int n, const double *x, int stride, double *y) {
  double max=x[0], den=0;
  for(int j=1;j<n;j++) if(x[j*stride]>max) max=x[j*stride];
  for(int j=0;j<n;j++) {
    y[j]=exp(x[j*stride]-max);
    den+=y[j];
  }
  for(int j=0;j<n;j++) y[j]/=den;
}

#if VERSION==1
int prob_v1(int m,int n,const double *x,double *y) {
  if(!valid(m,n)) return 1;
  for(int i=0;i<m;i++) row(n,x+n*i,1,y+n*i);
  return 0;
}
#else
/* The new entry expects a column-major input of the same logical shape. */
int prob_v2(int m,int n,const double *columns,double *y) {
  if(!valid(m,n)) return 1;
  for(int i=0;i<m;i++) row(n,columns+i,m,y+n*i);
  return 0;
}

#ifdef COMPAT
int prob_v1(int m,int n,const double *x,double *y) {
  if(!valid(m,n)) return 1;
  double columns[64];
  for(int i=0;i<m;i++)
    for(int j=0;j<n;j++) columns[j*m+i]=x[i*n+j];
  return prob_v2(m,n,columns,y);
}
#endif
#endif
