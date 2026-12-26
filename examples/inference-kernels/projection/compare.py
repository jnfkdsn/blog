"""Offline replay of the selection rule. No CUDA imports or new timings."""
from pathlib import Path
import json
import sys
from statistics import median

DATA = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'


def read(name):
    return json.loads((DATA/(name+'.json')).read_text())


def pair(row, a, b):
    samples = row['samples_us']
    delta = [x-y for x,y in zip(samples[a],samples[b],strict=True)]
    print(f'  {a} minus {b}  median {median(delta):.3f} us; {a} faster {sum(x<0 for x in delta)}/{len(delta)}')


def compare():
    train, test = read('contest_train'), read('contest_test')
    choices = read('selection')['picks']
    assert train['picks']==test['picks']==choices
    scores = {}
    for record in (train,test):
        for row in record['rows']:
            m,n,k = case = tuple(row['shape'])
            times = row['samples_us']
            assert set(times)==set(row['graphs'])==set(row['bytes'])==set(row['max_abs'])
            assert all(len(v)==15 for v in times.values()) and max(row['max_abs'].values())<.001
            assert max(row['bytes'].values())<=record['limit']
            tiles = ((m+31)//32)*(n//32)
            for name,slots in [('split2',tiles*2),('split8',tiles*8),('stream73',tiles+72)]:
                if 4096*slots>record['limit']:
                    assert name not in times
                else:
                    assert row['bytes'][name]==4096*slots and len(row['graphs'][name])==2
            scores[case] = {key:round(median(ts),3) for key,ts in times.items()}
            rank = sorted(times,key=scores[case].get)
            print(case,' '.join(f'{key}={scores[case][key]}' for key in rank))
            if m in (64,79):
                pair(row,'g1','cut64')
                if m==64 and 'lt4.0' in times:
                    pair(row,'cut64','lt4.0')
            if n==256 and 'lt4.1' in times:
                pair(row,'lt0.0','lt4.1')
                for key in ['lt0.0','lt4.0','lt4.1']:
                    print(' ',key,'config',row['config'][key],'grids',[node[1] for node in row['graphs'][key]])
    for choice in choices:
        m,n,k = dest = tuple(choice['shape'])
        src = min((tuple(r['shape']) for r in train['rows'] if r['shape'][1:]==[n,k]),
                  key=lambda t:abs(t[0]-m))
        pick = min(scores[src],key=scores[src].get)
        assert choice['source']==list(src) and choice['pick']==pick
        if pick not in scores[dest]:
            print(dest,pick,'unavailable here; query feasible candidates again')
            continue
        ratio = scores[dest][pick]/min(scores[dest].values())
        print(src,'->',dest,pick,f'{ratio:.3f} x best observed time')


def counts():
    profile = read('contest_counts')
    rows = {'g1':32,'two':32,'cut64':64,'cut128':128}
    for key,stats in profile['samples'].items():
        _,m,op = key.split('-')
        r = rows[op]
        pad = ((int(m)+r-1)//r)*r
        expected = pad*4096*2048//(16*8*16)
        count = profile['calls']
        measured = stats['sm__inst_executed_pipe_tensor.sum']/count
        print(key,'padded M',pad,'expected',expected,'observed',measured,
              'load sectors',stats['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']/count)
        assert measured==expected, 'check instruction shape, padding and replay range'


def pitches():
    record=read('pitch')
    for stride,row in record['samples'].items():
        requests=row['l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum']
        sectors=row['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']
        conflicts=row['l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum']
        assert row['sm__inst_executed_pipe_tensor.sum']==262144*record['calls']
        print(stride, 'FP16/row',sectors/requests,'sectors/request',
              32*sectors/record['calls']/2**20,'MiB/call',conflicts/record['calls'],'extra shared load conflicts')


if __name__=='__main__':
    compare()
    counts()
    if (DATA/'pitch.json').exists():
        pitches()
