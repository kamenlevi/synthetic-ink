"""A3 step 3b: training length (PROPOSAL_A3_v3.md). REAL ink only, the TRAINING half of cell 0A, seed 90, training loss only. Nothing is scored; no test half and no inner window is loaded.

Rule: progress = (chance loss - loss) / (chance loss - floor), a2.py's. Each reader needs the smallest count whose progress is within 5 points of the next doubling; both readers get the larger one; capped at 19,200, then named 'not flat'."""
import argparse, glob, json, os, sys, time, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import a3data as A, stem3
GRID, SEED, CELL = (9600, 19200, 38400), 90, '0A'
def main():
    if sys.argv[1] == 'pick': return pick(sys.argv[2], sys.argv[3])
    p = argparse.ArgumentParser(); [p.add_argument(n) for n in ('data', 'split', 'out', 'net')]; p.add_argument('steps', type=int); p.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); a = p.parse_args()
    assert a.dry or a.steps in GRID; assert a.device != 'mps' or (a.go and os.path.exists(a.go)), 'REFUSED: no gpuq grant'
    if os.path.exists(a.out): print('done already', a.out); return
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); print('precision', stem3.full_precision()); assert a.net in a2.NETS; import torch; torch.set_num_threads(2); q = json.load(open(a.split))['cells'][CELL]; D = A.Data(a.data, 0, set(q['train'])); assert set(D.names) == set(q['train']) and not set(D.names) & set(q['test']); TU = A.units(px, D, D.names); pool = a2.Pool(D, TU, D.names); ts = 1000 * SEED + zlib.crc32(CELL.encode()) % 997
    a2.train(pool, a.net, ts, 20, a.device); t = time.time(); n = 10 if a.dry else 200; a2.train(pool, a.net, ts, n, a.device); ms = 1000 * (time.time() - t) / n; print(f'{a.net} {a.steps}: {ms:.0f} ms per step, projected {a.steps * ms / 6e4:.0f} min', flush=True)
    t = time.time(); m, loss = a2.train(pool, a.net, ts, a.steps, a.device); dt = stem3.dtypes(m); print('reader parameters', dt, flush=True); s = time.time() - t; json.dump(dict(net=a.net, steps=a.steps, loss=loss, progress=(a2.CHANCE - loss) / (a2.CHANCE - a2.FLOOR), sec=s, ms_per_step=1000 * s / a.steps, dry=a.dry, precision=stem3.precision() | dict(params=dt), device=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, code={f: A.md5f(f'{HERE}/{f}') for f in ('length3.py', 'stem3.py', 'a3data.py')} | A.PIN, split=A.md5f(a.split)), open(a.out + '.tmp', 'w'), indent=1); os.replace(a.out + '.tmp', a.out); print(f'{a.net} {a.steps}: done in {s / 60:.1f} min', flush=True)
def need(P): return next((n for n, m in zip(GRID, GRID[1:]) if P[m] - P[n] <= .05), None)
def pick(d, width):
    R = [json.load(open(f)) for f in sorted(glob.glob(f'{d}/LEN_*.json'))]; assert R and not any(r['dry'] for r in R); o = {}
    for n in (width, 'H' + width): P = {r['steps']: r['progress'] for r in R if r['net'] == n}; assert set(P) == set(GRID), f'{n}: runs missing'; o[n] = need(P); print(n, {k: round(v, 3) for k, v in P.items()}, 'needs', o[n] or 'more than 19,200')
    flat = all(o.values()); s = max(v or 19200 for v in o.values()); json.dump(dict(steps=s, flat=flat, needs=o), open(f'{d}/LENGTH3.json', 'w')); print('BOTH READERS:', s, 'steps', '' if flat else '| NOT FLAT (cap)')
if __name__ == '__main__': main()
