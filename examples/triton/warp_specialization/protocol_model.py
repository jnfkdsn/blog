"""Finite CPU model of two completion events per ring slot; no GPU execution."""
from collections import deque
import json


def explore(depth, tiles, broken=None):
    # Slot=(state, generation): E empty, L loading, R ready, C consumed by MMA.
    initial = (0, 0, 0, tuple(('E', -1) for _ in range(depth)))
    todo = deque([(initial, [])]); seen = {initial}; terminal = 0
    while todo:
        (p, c, done, slots), trace = todo.popleft()
        if done == tiles:
            terminal += 1
            continue
        moves = []
        def push(event, p2, c2, done2, i, value):
            ss = list(slots); ss[i] = value
            moves.append(((p2, c2, done2, tuple(ss)), trace + [event]))
        if p < tiles and (slots[p % depth][0] == 'E' or broken == 'no_empty'):
            i = p % depth
            if slots[i][0] != 'E':
                return {'violation': 'overwrite before MMA completion', 'trace': trace + [f'load.start({p})']}
            push(f'load.start({p})', p+1, c, done, i, ('L', p))
        for i, (state, tile) in enumerate(slots):
            if state == 'L':
                push(f'load.complete({tile})', p, c, done, i, ('R', tile))
        expected = ('R', c)
        if c < tiles and (slots[c % depth] == expected or broken == 'no_ready'):
            i = c % depth
            if slots[i] != expected:
                return {'violation': 'read before this generation arrives', 'trace': trace + [f'mma.start({c})']}
            push(f'mma.start({c})', p, c+1, done, i, ('C', c))
        if slots[done % depth] == ('C', done):
            push(f'mma.complete({done})', p, c, done+1, done % depth, ('E', done))
        assert moves, (depth, tiles, trace, 'deadlock')
        for state, path in moves:
            if state not in seen:
                seen.add(state); todo.append((state, path))
    assert terminal > 0
    return {'states': len(seen), 'terminal_states': terminal, 'safe': True}


if __name__ == '__main__':
    result = {'model': 'finite state protocol, not hardware validation',
              'correct': {f'{s}slots_{n}tiles': explore(s,n) for s in (2,3) for n in (1,2,6,8)},
              'negative': {kind: explore(2,6,kind) for kind in ('no_empty','no_ready')}}
    assert all('violation' in v for v in result['negative'].values())
    print(json.dumps(result, indent=2))
