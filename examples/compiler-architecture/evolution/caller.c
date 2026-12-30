#include <stdio.h>
/* Old header. Compile and link this caller only once. */
extern int prob_v1(int m,int n,const double *row_order,double *out);
int main(void) {
  double scores[]={0.,0.,2.,0.,1.,2.}, out[6];
  if(prob_v1(2,3,scores,out)) return 1;
  for(int i=0;i<6;i++) printf("%a\n",out[i]);
  return 0;
}
