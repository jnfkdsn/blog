"""Matrix FLOPs in chapters 43 and 44. All counts are for one sequence."""


def pairs(t, w):
    n = min(t, w)
    return n*(n+1)//2 + (t-n)*w


def qwen():
    d, f, v, depth, kv = 896, 4864, 151936, 24, 128
    project = 2*d*(d+kv)
    body = depth*(project + 3*d*f)
    n = body + v*d
    other = depth*(d+2*kv + 2*d)+d  # QKV biases and RMSNorm scales
    print('Qwen2.5-0.5B', 'attention', project, 'FF', 3*d*f, 'body', body,
          'logits', v*d, 'matrix count', n, 'model', n+other)
    print('equal linear and causal attention at T =', n/(depth*d)-1)
    for t in (1, 2048, 32768):
        linear = 6*t*n
        interaction = 12*d*depth*pairs(t, t)
        print('T', t, 'linear', linear, 'causal pairs', interaction,
              'interaction/linear %.6f' % (interaction/linear))
    for window in (128, 32768):
        t = 32768
        print('visible pairs at T=32768 W=', window, pairs(t, window))
    assert n+other == 494032768


def experts():
    d, f, e, k = 5120, 2304, 384, 6
    size = 3*d*f
    print('one expert', size, 'bank with shared expert', (e+1)*size,
          'selected plus shared', (k+1)*size, 'router', d*e)
    print('forward FLOPs', 2*((k+1)*size + d*e))
    print('128 rows, distinct experts per row, routed calls', 128*k,
          'min/max distinct routes', k, min(e, 128*k))


if __name__ == '__main__':
    qwen()
    experts()
