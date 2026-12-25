"""Check that a superficially plausible record cannot silently lose the control."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from condition import audit_fields, word_table
from vocabulary import CHECKPOINT


def must_reject(name, record, change, check, reason=None):
    broken=deepcopy(record)
    change(broken)
    try:
        with redirect_stdout(StringIO()):
            check(broken)
    except (ValueError, AssertionError) as exc:
        if reason is not None and reason not in str(exc):
            raise
        print(name, 'rejected' + (f' ({exc})' if reason else ''))
    else:
        raise AssertionError(f'accepted altered record: {name}')


if __name__=='__main__':
    source=json.loads(CHECKPOINT.with_name('model.json').read_text())
    field,words=source['field'],source['words']
    with redirect_stdout(StringIO()):
        audit_fields(field)
        word_table(words)
    print('original accepted')

    def free13(d):
        return next(t for t in d['trials'] if t['limit']==13)

    def unchosen_nan(d):
        free13(d)['scores'][2][2]=float('nan')

    def same_winner(d):
        free13(d)['scores'][2][1]=33

    def removed(d):
        d['trials'].remove(free13(d))

    def duplicate(d):
        d['trials'].append(deepcopy(free13(d)))

    def no_intervention(d):
        d['forced']=deepcopy(free13(d))

    def hidden_change(d):
        # Step 11 is unique to this history. Change both the candidate scores
        # and the full-vocabulary winner, but keep the recorded choice of 22.
        t=d['forced']
        assert t['trace'][10][2:]==[[17,22],22,22]
        t['scores'][10][0]=36.
        t['trace'][10][4]=17

    for fault in [unchosen_nan,same_winner,removed,duplicate,no_intervention]:
        must_reject(fault.__name__,field,fault,audit_fields)
    must_reject("hidden_change",field,hidden_change,audit_fields,"unexpected intervention at step 11")

    def repeat_row(d):
        d['rows'].append(deepcopy(d['rows'][0]))

    must_reject('duplicate prefix',words,repeat_row,word_table)
