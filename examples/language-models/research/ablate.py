"""Evaluate the same backgrounds at fixed weights and after training. CSV to stdout."""
import csv
import sys
import torch
from trial import train, measure, cost, STEPS

CASES = [(8, 2), (16, 2), (16, 4), (16, 6), (16, 7), (16, 12),
         (64, 7), (64, 12), (64, 60)]
MATCH = STEPS * cost(False) // cost(True)


def records():
    for seed in range(5):
        for label in ('local', 'global', 'copy'):
            wide = label != 'local'
            for step, model in train(seed, wide, copy_hint=label == 'copy'):
                if step not in (20, 40, 80, MATCH, STEPS):
                    continue
                tests = CASES if step == STEPS else [(16, 6), (16, 12)]
                masks = [False, True] if step == STEPS else [wide]
                for current in masks:
                    for t, d in tests:
                        result = measure(model, current, t, d)
                        yield (seed, label, step, int(current), t, d, *result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('seed,train,step,wide,T,d,accuracy,agree,conflict,loss'.split(','))
    writer.writerows(records())
