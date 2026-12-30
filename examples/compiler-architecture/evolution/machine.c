/* Example host for the two generated widths. The test source counts visits. */
#include <assert.h>
#include <math.h>
#include <stdio.h>

typedef struct {
  double x[3], w[3][6], b[6];
  int once, seen[6], reads;
} Source;
typedef struct { int index; double p; } Answer;
typedef struct { int n; unsigned saved; } Plan;

static double score(Source *s,int j) {
  assert(!s->once || !s->seen[j]);
  s->reads++;
  s->seen[j]=1;
  double v=0;
  for(int k=0;k<3;k++) v+=s->x[k]*s->w[k][j];
  return v+s->b[j];
}
#include "program.inc"

/* The low bits must describe a prefix that fits the supplied workspace. */
static int interpret(Plan p, Source *src, double *buf, int cap, Answer *out) {
  if(p.n<1 || p.n>6 || cap<0 || cap>4 || (cap && !buf)) return 0;
  unsigned full=(1u<<p.n)-1;
  if(p.saved>full || p.saved>=(1u<<cap) || (p.saved&(p.saved+1)) ||
     (src->once && p.saved!=full)) return 0;
  double hi=-INFINITY, den=0;
  int at=0;
  for(int j=0;j<p.n;j++) {
    double v=score(src,j);
    if(p.saved&(1u<<j)) buf[j]=v;
    if(v>hi){hi=v; at=j;}
  }
  for(int j=0;j<p.n;j++) {
    double v=(p.saved&(1u<<j)) ? buf[j] : score(src,j);
    den+=exp(v-hi);
  }
  *out=(Answer){at,1./den};
  return 1;
}

static void trial(Source base, int n, int once, int cap, int show) {
  /* The oracle is an independent copy of the source, not an extra consumer. */
  Source ref=base;
  double v[6], hi=-INFINITY, den=0;
  int at=0;
  for(int j=0;j<n;j++) {
    v[j]=score(&ref,j);
    if(v[j]>hi){hi=v[j]; at=j;}
  }
  for(int j=0;j<n;j++) den+=exp(v[j]-hi);
  for(int use_plan=0;use_plan<=1;use_plan++) {
    Source s=base;
    s.once=once;
    Answer out={-1,0};
    double tmp[4];
    const Plan *plans=n==4?variants_4:variants_6;
    int ok=use_plan ? interpret(plans[cap>0],&s,cap?tmp:NULL,cap,&out) :
                      (n==4?compiled_4:compiled_6)(&s,&out);
    assert(ok==(!once || (use_plan && cap>=n)));
    if(ok) {
      assert(out.index==at && out.p==1./den);
      assert(s.reads==2*n-(use_plan?cap:0));
    } else assert(s.reads==0 && out.index==-1);
    if(show) printf("%d %s slots=%d %s reads=%d index=%d p=%.7f\n",n,
      once?"once":"repeat",cap,use_plan?"plan":"code",s.reads,out.index,out.p);
  }
}

int main(void) {
  for(int t=0;t<=32;t++) {
    Source base={.x={2,-1,1}, .b={0,2,2,-1,1,-2}};
    if(t)
      for(int k=0;k<3;k++)
        for(int j=0;j<6;j++) base.w[k][j]=(t*(k+1)+j*t*t)%13-6;
    for(int n=4;n<=6;n+=2)
      for(int once=0;once<2;once++)
        for(int cap=0;cap<=4;cap+=4) trial(base,n,once,cap,t==0);
  }
  puts("528 attempts checked");
}
