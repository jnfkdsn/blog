// The four DSOs expose the same MLIR C wrapper. Linux x86-64, one thread.
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <inttypes.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct { float *base, *data; int64_t offset, length, stride; } View;
typedef void (*Kernel)(View *, View *);
static const char *names[] = {"scalar", "auto", "masked", "split"};
static Kernel kernels[4];

static View view(float *p, int n) {
  return (View){p, p, 0, n, 1};
}
static float input(int i) { return (float)(i % 103 - 51) * 0.25f; }
static float expected(int i) { return (input(i) + 1.f) * 2.f; }

// In addition to checking output values, check the storage on both sides.
static void check(Kernel f, int n, int xshift, int yshift) {
  _Alignas(64) float a[1090], b[1090];
  int x = 8+xshift, y = 8+yshift;
  for (int i=0; i<1090; ++i) {
    a[i] = (i>=x && i<x+n) ? input(i-x) : -101.f;
    b[i] = -103.f;
  }
  View X = view(a+x,n), Y = view(b+y,n);
  f(&X,&Y);
  for (int i=0; i<1090; ++i) {
    assert(a[i] == ((i>=x && i<x+n) ? input(i-x) : -101.f));
    assert(b[i] == ((i>=y && i<y+n) ? expected(i-y) : -103.f));
  }
}

// A sentinel does not reveal an over-read. End each live range at a page
// boundary and protect the following page. This checks the tested executions.
static float *pages(size_t size) {
  char *p = mmap(NULL, 2*size, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
  assert(p != MAP_FAILED);
  assert(mprotect(p+size,size,PROT_NONE)==0);
  return (float *)p;
}
static void guard(Kernel f, int n) {
  size_t size = (size_t)sysconf(_SC_PAGESIZE);
  assert(n>0 && n*sizeof(float)<size);
  float *a=pages(size), *b=pages(size);
  float *x=a+(size/sizeof(float)-n), *y=b+(size/sizeof(float)-n);
  for (int i=0; i<n; ++i) { x[i]=input(i); y[i]=-103.f; }
  assert(mprotect(a,size,PROT_READ)==0);
  View X=view(x,n), Y=view(y,n);
  f(&X,&Y);
  for (int i=0; i<n; ++i) assert(y[i]==expected(i));
  assert(munmap(a,2*size)==0);
  assert(munmap(b,2*size)==0);
}

static int64_t now(void) {
  struct timespec t;
  assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return t.tv_sec*INT64_C(1000000000)+t.tv_nsec;
}
static void measure(int n) {
  int reps = (1<<23)/n;
  if (reps<3) reps=3;
  if (reps>200000) reps=200000;
  float *x, *y;
  assert(posix_memalign((void **)&x,64,n*sizeof(float))==0);
  assert(posix_memalign((void **)&y,64,n*sizeof(float))==0);
  for (int i=0;i<n;++i) x[i]=input(i);
  View X=view(x,n), Y=view(y,n);
  for(int round=0;round<12;++round) {
    for(int pos=0;pos<4;++pos) {
      int v=(pos+round)%4;
      Kernel f=kernels[v];
      for(int i=0;i<n;++i) y[i]=-103.f;
      for(int i=0;i<8;++i) f(&X,&Y);
      for(int i=0;i<n;++i) assert(y[i]==expected(i));
      int64_t start=now();
      for(int i=0;i<reps;++i) f(&X,&Y);
      int64_t elapsed=now()-start;
      for(int i=0;i<n;++i) assert(y[i]==expected(i) && x[i]==input(i));
      printf("%d %d %d %s %d %" PRId64 "\n",n,round,pos,names[v],reps,elapsed);
    }
  }
  free(y);
  free(x);
}
int main(int argc, char **argv) {
  _Static_assert(sizeof(View)==40, "descriptor ABI mismatch");
  for(int v=0;v<4;++v) {
    char path[80];
    snprintf(path,sizeof(path),"./%s.so",names[v]);
    void *h=dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if(!h) { fprintf(stderr,"%s\n",dlerror()); return 1; }
    kernels[v]=(Kernel)dlsym(h,"_mlir_ciface_elementwise");
    assert(kernels[v]);
  }
  if(argc==2 && !strcmp(argv[1],"time")) {
    fprintf(stderr,"cpu at start: %d\n",sched_getcpu());
    const int counts[]={7,11,1024,65536,65539,4194304};
    puts("N round position variant repeats total_ns");
    for(unsigned i=0;i<sizeof(counts)/sizeof(counts[0]);++i) measure(counts[i]);
    fprintf(stderr,"cpu at end: %d\n",sched_getcpu());
    return 0;
  }
  const int lengths[]={0,1,2,3,4,5,7,8,9,10,11,15,16,17,31,32,33,1025};
  for(int v=0;v<4;++v) {
    for(unsigned i=0;i<sizeof(lengths)/sizeof(lengths[0]);++i)
      for(int x=0;x<4;++x)
        for(int y=0;y<4;++y) check(kernels[v],lengths[i],x,y);
    for(int n=1;n<=33;++n) guard(kernels[v],n);
    printf("%s: 18 lengths x 16 alignments, 33 guarded tails OK\n",names[v]);
  }
}
