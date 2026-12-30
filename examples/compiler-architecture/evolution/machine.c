/* Example host for the two generated widths. The test source counts visits. */
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
  double x[3], w[3][6], b[6];
  int once, seen[6], reads;
  const double *stream;  /* Optional source of exact scores for the six-column test. */
} Source;
typedef struct { int index; double p; } Answer;
typedef struct { int n; unsigned saved; } Plan;

static double score(Source *s,int j) {
  assert(!s->once || !s->seen[j]);
  if(s->stream) assert(s->reads==j);
  s->reads++;
  s->seen[j]=1;
  if(s->stream) return s->stream[j];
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

/* Four slots in column order, with the first maximum kept separately.
   The live input register can hold the last column until the reduction ends. */
static int six_once(Source *s, double *buf, int cap, Answer *out) {
  if(cap!=4 || !buf) return 0;
  double hi=score(s,0);
  int at=0;
  for(int j=1;j<5;j++) {
    double current=score(s,j);
    if(current>hi) {
      for(int k=j-1;k>at;k--) buf[k]=buf[k-1];
      buf[at]=hi;
      hi=current;
      at=j;
    } else buf[j-1]=current;
  }
  double last=score(s,5), den=0;
  int wins=last>hi;
  for(int j=0;j<5;j++)
    den+=exp((j==at ? hi : buf[j-(j>at)]) - (wins ? last : hi));
  den+=exp(last-(wins ? last : hi));
  *out=(Answer){wins ? 5 : at,1./den};
  return 1;
}

static const Answer untouched={-1,-2.5};

static void rejected(Source *s, Answer out) {
  assert(s->reads==0 && out.index==untouched.index && out.p==untouched.p);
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
    Answer out=untouched;
    double tmp[4];
    const Plan *plans=n==4?variants_4:variants_6;
    int ok=use_plan ? interpret(plans[cap>0],&s,cap?tmp:NULL,cap,&out) :
                      (n==4?compiled_4:compiled_6)(&s,&out);
    assert(ok==(!once || (use_plan && cap>=n)));
    if(ok) {
      assert(out.index==at && out.p==1./den);
      assert(s.reads==2*n-(use_plan?cap:0));
    } else rejected(&s,out);
    if(show) printf("%d %s slots=%d %s reads=%d index=%d p=%.7f\n",n,
      once?"once":"repeat",cap,use_plan?"plan":"code",s.reads,out.index,out.p);
  }
}

static void check_six(void) {
  const double alphabet[]={-DBL_MAX,-37.,-0.,0.,1.,DBL_MAX};
  for(int id=0;id<46656;id++) {
    double z[6], buf[4], den=0;
    int at=0, digits=id;
    for(int j=0;j<6;j++,digits/=6) {
      z[j]=alphabet[digits%6];
      if(z[j]>z[at]) at=j;
    }
    for(int j=0;j<6;j++) den+=exp(z[j]-z[at]);
    double expected=1./den;
    Source s={.once=1,.stream=z};
    Answer out=untouched;
    int ok=six_once(&s,NULL,0,&out);
    assert(!ok);
    rejected(&s,out);
    ok=six_once(&s,buf,4,&out);
    assert(ok && s.reads==6 && out.index==at);
    assert(!memcmp(&out.p,&expected,sizeof(expected)));
  }
  puts("six_once: 46656 rows, four slots read six scores, zero slots refused before reading");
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
  puts("528 attempts checked (code and plan)");
  check_six();
}
