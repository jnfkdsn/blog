"""Check independent T2/T3 learner rules; does not write learner files."""
import argparse,importlib.util,random
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--part',required=True,choices=['2','3']);p.add_argument('--implementation',type=Path,default=Path(__file__).with_name('exercises')/'analysis_rules.py');a=p.parse_args()
    spec=importlib.util.spec_from_file_location('learner',a.implementation);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    if a.part=='2':
        for args,want in [((8,1,1,8),8),((8,1,8,1),1),((1,4,8,1),4),((4,1,1,2),2)]:
            got=m.add_contiguity(*args);assert got==want,(args,got,want)
        print('T2: constant + ramp, two ramps, partial groups passed')
    else:
        for n in [1,2,4,8,16,32]:
            ds=m.reduction_distances(n);v=list(range(n))
            for d in ds:
                assert 0<d<n and d&(d-1)==0
                old=v[:];v=[old[i]+old[i^d] for i in range(n)]
            assert v==[sum(range(n))]*n,(n,ds,v)
        print('T3: lane-group all-reduce, including singleton, passed')
if __name__=='__main__':main()
