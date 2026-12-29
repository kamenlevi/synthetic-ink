"""the test rules (c), ALLOWED ONCE: do the gate's real-ink readers fit the real letters they were trained on? It tells the paint from the reader.
TAG ON EVERY PRINT: R's own training letters, which are A's test letters in the other cell; a fit, not a result; A's read is not reopened.

MEASURE, the gate's own real-letters line: AUC of the reader's answer to a crop with ink against that crop's labels, minus AUC of the same reader's answer to a BLANK crop of the same cell's training windows against the same labels. 320 place-free crops a cell. gate4.add: 95 %, places and seeds.
PRINTED: per cell and scroll, plus the 33-window line already printed by the gate (+.035 [+.008, +.062], quoted, not computed). No value per letter, place or window is printed or stored.
READING FRAME (the judge's, not binding), 'fits' = lower end above +.05: both scrolls = the reader can learn real ink with this recipe, so what fails at 0814 is the paint; only 0139 = 0814 is hard for this reader, real or painted; neither = the 2D reader or its training length is the weak point, and the gate says little about paint. A scroll with under 10 places in a cell: 'too few places', nothing is read.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, gate4 as G, cutter as C; A, M = G.A, G.M
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'runs', 'result')]; p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', action='store_true'); a = p.parse_args(); assert not os.path.exists(a.result), 'REFUSED: this reading exists; it is allowed once'; assert a.device != 'mps' or a.go and os.path.exists(a.go), 'REFUSED: no gpuq grant'; import torch; torch.set_num_threads(4); cv2.setNumThreads(1)
    cg5, px, a2, run = A.frozen(); sp = json.load(open(a.split)); z = {w['win']: w['sample'] for w in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}; show = lambda v: f'{v[0]:+.3f} [{v[0] - v[1]:+.3f}, {v[0] + v[1]:+.3f}]'; O = {}
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}R's own training letters, which are A's test letters in the other cell; a fit, not a result; A's read is not reopened. Ink minus blank crops of the same cell, {a.n} place-free crops a cell, 95 %, places and seeds.")
    for c in ('0B', '1B'):
        D, TU, W, src, ink = G.world(a.pack, px, a2, c, a.split, a.ink, sp, 1); out = lambda m, L: np.concatenate([m(torch.from_numpy(np.stack(L[b:b + 16]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 16)]); bl = None
        for arm in 'RSB':
            q = G.pool(arm, a2, px, D, TU, W, 1, ink, src); T = [q.one(np.random.default_rng([7373, A.CELLS.index(c), j])) for j in range(a.n)]
            if bl is None: bl = [np.ascontiguousarray(x) for b in range(-(-a.n // 8)) for x in q.batch(np.random.default_rng([5, b]))[0][8:]][:a.n]
            U = []
            for s in G.SEEDS[c]:
                f = f'{a.runs}/G4__{arm}__{c}__s{s}'; J = json.load(open(f + '.json')); assert (J['arm'], J['cell'], J['seed']) == (arm, c, s) and A.md5f(f + '.pt') == J['weights'] and (a.dry or J['steps'] == G.STEPS) and J['code'] == G.code(), f'REFUSED: {f}'; m = px.build_net(a2.NETS['S']); m.load_state_dict(torch.load(f + '.pt', map_location='cpu')); m = m.to(a.device).eval()
                with torch.no_grad(): U.append([G.auc(x, t[1]) - G.auc(b, t[1]) for x, b, t in zip(out(m, [np.ascontiguousarray(t[0]) for t in T]), out(m, bl), T)])
            U = np.array(U); g = np.array([D.seg[t[3][0]] for t in T]); sc = np.array([z[t[3][0]] for t in T])
            for k in sorted(set(sc)):
                i = sc == k; np_ = len(set(g[i])); v = G.add([U[:, i]], [g[i]]) if np_ >= 10 else None; w = '' if v is None else 'FITS' if v[0] - v[1] > .05 else 'not shown to fit'; O[f'{c} {arm} {k}'] = [*v, w] if v else 'too few places'; print(f"  {c}, {dict(R='real ink, reader R on its own real letters', S='reader S on its own painted letters', B='reader B on its own painted letters')[arm]}, {k}: " + (f'{show(v)} {w}' if v else 'too few places') + f' | {i.sum()} crops, {np_} places', flush=True)
    print('  quoted from the gate: R on the real letters of the 33 windows +.035 [+.008, +.062]'); json.dump(dict(O, code=G.code(), reader=A.md5f(os.path.abspath(__file__))), open(a.result, 'w'), indent=1)
if __name__ == '__main__': main()
