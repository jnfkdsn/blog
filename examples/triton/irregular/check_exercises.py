"""Independent task checks; --reference validates the checker without editing TODOs."""
import argparse
import torch
import exercises


def reference_combine(z, inverse, weights):
    t,k=weights.shape
    y=torch.zeros(t,z.shape[1],dtype=weights.dtype)
    for token in range(t):
        for slot in range(k):
            y[token]+=weights[token,slot]*z[inverse[token*k+slot]].to(weights.dtype)
    return y


def check_combine(fn):
    torch.manual_seed(840)
    count=0
    for t in [0,1,7,19]:
        for k in [1,2,3]:
            for d in [1,7]:
                permutation=torch.randperm(t*k)
                inverse=torch.empty_like(permutation)
                inverse[permutation]=torch.arange(t*k)
                z=torch.randn(t*k,d,dtype=torch.float32)
                w=torch.softmax(torch.randn(t,k,dtype=torch.float64),dim=1)
                got=fn(z,inverse,w)
                assert got.shape==(t,d) and got.dtype==w.dtype
                torch.testing.assert_close(got,reference_combine(z,inverse,w),atol=1e-12,rtol=1e-12)
                # Changing one assignment affects exactly its original token.
                if t:
                    p=(t*k)//2; changed=z.clone(); changed[p,0]+=8
                    delta=fn(changed,inverse,w)-got
                    q=int(permutation[p]); expected=torch.zeros_like(got)
                    expected[q//k,0]=8*w[q//k,q%k]
                    torch.testing.assert_close(delta,expected,atol=5e-7,rtol=1e-7)
                count+=1
    return count


def check_workers(fn):
    count=0
    for total in [0,1,5,16,33,129]:
        for workers in [1,2,4,24,64]:
            assigned=[]
            for worker in range(workers):
                tasks=list(fn(worker,workers,total))
                assert tasks==sorted(set(tasks))
                assert all(0<=q<total and q%workers==worker for q in tasks)
                assigned+=tasks
            assert sorted(assigned)==list(range(total))
            count+=1
    return count


def main():
    p=argparse.ArgumentParser();p.add_argument('--part',choices=['1','2','all'],default='all')
    p.add_argument('--reference',action='store_true');args=p.parse_args()
    if args.part in ['1','all']:
        fn=reference_combine if args.reference else exercises.combine_assignments
        print(f'combine: {check_combine(fn)} cases passed')
    if args.part in ['2','all']:
        fn=(lambda p,w,q: [i for i in range(q) if i%w==p]) if args.reference else exercises.worker_tasks
        print(f'workers: {check_workers(fn)} cases passed')


if __name__=='__main__':main()
