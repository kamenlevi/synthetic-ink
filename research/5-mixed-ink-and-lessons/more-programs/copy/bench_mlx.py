"""bench_mlx.py SECONDS (lab copy): the same teaching pass written for MLX, fixed norms, MADE-UP weights and crops: does its compiler or its 3 x 3 filter beat torch's? CPU=1 on the processor with a tiny net"""
import os, sys, time; T0 = time.time(); import mlx.core as mx; LIMIT = float(sys.argv[1]); SM = os.environ.get('CPU') == '1'
if SM: mx.set_default_device(mx.cpu)
W, N, D = ((4, 4, 8, 4, 4), (1,) * 5, (1,) * 4) if SM else ((48, 96, 192, 384, 640), (2, 3, 4, 5, 6), (3, 3, 2, 2)); DT = mx.float32 if SM else mx.float16; B = 2; P = 32 if SM else 128; Q = 8 if SM else 16; mx.set_memory_limit(int(11e9)); mx.set_cache_limit(int(1e9)); say = lambda *a: print(f'{time.time() - T0:6.1f} s', *a, flush=True)
K = {}
def f3(k, o, c): K[k] = mx.random.normal((o, 3, 3, 3 * c)).astype(DT) * (2 / (27 * c)) ** .5 * .5
def f1(k, o, c): K[k] = mx.random.normal((o, 1, 1, c)).astype(DT) * c ** -.5
def nm(k, c): K[k + 'a'], K[k + 'b'] = mx.ones((c,), DT), mx.zeros((c,), DT)
def bl(k, c): [(nm(f'{k}{j}', c), f3(f'{k}{j}w', c, c)) for j in (0, 1)]
f3('stem', W[0], 1); [bl(f'e{i}.{j}.', W[i]) for i in range(5) for j in range(N[i])]; [(nm(f'n{i}', W[i]), f3(f'n{i}w', W[i + 1], W[i])) for i in range(4)]
for j, i in enumerate((3, 2, 1, 0)): f1(f'u{j}', W[i], W[i + 1]); nm(f'f{j}', 2 * W[i]); f1(f'f{j}w', W[i], 2 * W[i]); [bl(f'd{j}.{n}.', W[i]) for n in range(D[j])]
nm('h', W[0]); f1('hw', 1, W[0]); K['depth'] = mx.zeros((16,)); mx.eval(K)
def stack(x, s): b, d, h, w, c = x.shape; p = mx.pad(x, ((0, 0), (1, 1), (0, 0), (0, 0), (0, 0))); return mx.concatenate([p[:, 0:d:s], p[:, 1:d + 1:s], p[:, 2:d + 2:s]], -1).reshape(-1, h, w, 3 * c)
def silu(x): return x * mx.sigmoid(x)
def c3(x, k, s=1, st=1): b = x.shape[0]; y = mx.conv2d(stack(x, s), k, st, 1); return y.reshape(b, -1, *y.shape[1:])
def c1(x, k): b = x.shape[0]; y = mx.conv2d(x.reshape(-1, *x.shape[2:]), k); return y.reshape(b, -1, *y.shape[1:])
def nx(K, k, x): return silu(x * K[k + 'a'] + K[k + 'b'])
def res(K, x, k): return x + c3(nx(K, k + '1', c3(nx(K, k + '0', x), K[k + '0w'])), K[k + '1w'])
def up(x, d):
    b, d0, h, w, c = x.shape; y = mx.repeat(mx.repeat(x, 2, 2), 2, 3); return y if d == d0 else mx.repeat(y, d // d0, 1)          # nearest: for the clock alone
def net(K, x):
    x = c3(x[..., None], K['stem']); keep = []
    for i in range(5):
        for j in range(N[i]): x = res(K, x, f'e{i}.{j}.')
        if i < 4: keep.append(x); x = c3(nx(K, f'n{i}', x), K[f'n{i}w'], 1 if i == 0 else 2, 2)
    for j, i in enumerate((3, 2, 1, 0)):
        k = keep[i]; x = c1(up(x, k.shape[1]), K[f'u{j}']); x = c1(nx(K, f'f{j}', mx.concatenate([x, k], -1)), K[f'f{j}w'])
        for n in range(D[j]): x = res(K, x, f'd{j}.{n}.')
    x = c1(nx(K, 'h', x), K['hw'])[..., 0].astype(mx.float32); return (x * mx.softmax(K['depth']).reshape(1, 16, 1, 1)).sum(1)
def loss(K, x, y): z = net(K, x)[:, Q:-Q, Q:-Q]; return (mx.logaddexp(z, mx.zeros_like(z)) - (.25 + .5 * y) * z).mean()
for name, wrap in (('plain', lambda f: f), ('compiled', mx.compile)):
    if os.environ.get('ONLY', name) != name: continue
    f = wrap(mx.value_and_grad(loss)); x = mx.random.uniform(shape=(B, 16, P, P)).astype(DT); y = (mx.random.uniform(shape=(B, P - 2 * Q, P - 2 * Q)) < .2).astype(mx.float32); t = []
    for n in range(5):
        if time.time() - T0 > LIMIT - 5: break
        a = time.perf_counter(); l, g = f(K, x, y); mx.eval(l, g); t.append(time.perf_counter() - a); del g
    if len(t) > 1: say(f'mlx {name}: {sorted(t[1:])[len(t[1:]) // 2]:.3f} s for {B} windows of 128 px = {sorted(t[1:])[len(t[1:]) // 2] * 4 / B:.3f} s a pass of four; first {t[0]:.2f}; peak {mx.get_peak_memory() / 2 ** 30:.1f} GB, loss {float(l):.3f}')
say('MLX DONE')
