"""lab bench 3D READING CODE (the test rules(a)-(b) 7b55ef0a; the checker 17:41 C). The 0211 bench's reading in 3D, and its stage-0 proof.
MEASURE, (99) 1(a): GAIN = AUC in a painted crop minus AUC in the same crop without paint (gate4.auc), per reader and crop; 95 % over places and
  seeds by gate4.add; words and bars of read_learn3d 0f2969ff: LEARNED if the lower end is above +.05; TOO HARD TO LEARN if the mean is under
  +.05 or the range takes in 0; else OPEN. Beside it, as read_learn3d prints them: own letters (never learning), MEMORY = own bare crops' AUC
  - .5, held-out spots = held-out bare crops' AUC - .5.
STAGE 0, THE LEARNED HALF, (99) 1(b): 'l3' re-reads today's 8 XS readers (T3__XS__1A__s121-124, T3__XS__1B__s131-134; L3_SEAL be512fc8) on
  L3_READ's own crops: draw 7878, 320 a cell, gate4's world and pool, arm S paint, 0814 at .068, cells 1B on 1A and 1A on 1B pooled.
  It must give L3_READ ce2028ab's 0814 line within .002 on the value and on each end (+.093 [+.078, +.108]), with the same word.
  Painted crops and bare papyrus only: no real letter is scored, so PLAN_PROOF3's one reading of these readers (real letters) is untouched.
  0139 and cell 0B are not read.
HOW: each cell's crops are made ONCE (same rng [7878, cell, j] as read_learn3d, a fresh world a cell) and read in chunks of 8 by all 8
  readers: own crops for the cell's own 4, held-out crops for the other 4. Streamed, so memory stays small. Per-crop AUCs are saved (OUT.npz).
DRY (--dry N): N crops a cell; ALSO rebuilds them with read_learn3d's own crops() and reads them with its own batching, and stops unless the
  crops are byte-equal and every AUC is equal (1e-6). Writes nothing but its log.

Report-only; GPU only through the painter lab's queue (--go); CPU at nice 17 + taskpolicy -b, 4 threads, under 4 GB."""
import argparse, hashlib, json, os, sys, time
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
F = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, F)
import numpy as np, cv2, learn3d as L3
T3 = L3.T3; G, A = T3.G, T3.A
SC, T = 'PHerc0814', .068
WAYS = (('1B', '1A'), ('1A', '1B'))                                     # (reader cell, held-out cell), read_learn3d's order
WANT = {c: [f'T3__XS__{c}__s{s}' for s in L3.SEEDS[c]] for c, _ in WAYS}
SEAL_MD5, READ_MD5, TOL, BS = 'be512fc8019e28dd71eb197a73e2a6be', 'ce2028aba714cd9ad4631f7256490e55', .002, 8


def stop(x): sys.exit('REFUSED: ' + x)
def md5(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def word(v): return 'LEARNED' if v[0] - v[1] > .05 else 'TOO HARD TO LEARN' if v[0] < .05 or v[0] - v[1] <= 0 else 'OPEN'
def ln(v): return f'{v[0]:+.3f} [{v[0] - v[1]:+.3f}, {v[0] + v[1]:+.3f}]'
def rng(X, g): return G.add([np.stack(X)], [g])                         # one direction: (seeds, crops) and the crops' places


def readers(a, px, a2, torch):
    md5(a.seal) == SEAL_MD5 or stop('not L3_SEAL be512fc8'); Z = json.load(open(a.seal))
    Z['arm'] == 'XS' and Z['steps'] == T3.STEPS and not Z['dry'] or stop('seal: arm, length or dry')
    md5(a.split) == Z['split'] or stop('other split')
    M = {}
    for c, _ in WAYS:
        for n in WANT[c]:
            f = f'{a.weights}/{n}.pt'; md5(f) == Z['weights'][n] or stop(f'{n} is not the sealed weight')
            m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); M[n] = m.to(a.device).eval()
    return M


def source(a, px, a2, d, sp):
    """read_learn3d's crops() world and pool for cell d, 0814 at .068; returns (D, pool)"""
    D, TU, W, src, ink = G.world(a.pack, px, a2, d, a.split, a.ink, sp, 1)
    ink.plain_by = [b[[ink.sc[i] == SC for i in b]] for b in ink.plain_by]; all(len(b) for b in ink.plain_by) or stop('a class is empty')
    abs(ink.V['S'][SC]['t'] - T) < .001 or stop('other strength')
    return D, G.pool('S', a2, px, D, TU, W, 1, ink, src)


def aucs(m, X, Y, dev, torch):
    o = m(torch.from_numpy(np.stack([np.ascontiguousarray(x) for x in X]).astype(np.float32)).to(dev)).float().cpu().numpy().reshape(-1, 128, 128)
    return [G.auc(p, y) for p, y in zip(o, Y)]


def read_cell(a, px, a2, d, sp, M, torch, n):
    """all 8 readers on cell d's crops j < n: AUC painted and bare per reader and crop, and each crop's place"""
    D, q = source(a, px, a2, d, sp); P = {k: np.zeros(n) for k in M}; B = {k: np.zeros(n) for k in M}; g, keep = [], []
    for j0 in range(0, n, BS):
        Q = [q.one(np.random.default_rng([7878, A.CELLS.index(d), j])) for j in range(j0, min(n, j0 + BS))]; g += [D.seg[x[3][0]] for x in Q]
        if a.dry: keep += Q
        with torch.no_grad():
            for k, m in M.items(): P[k][j0:j0 + len(Q)] = aucs(m, [x[0] for x in Q], [x[1] for x in Q], a.device, torch); B[k][j0:j0 + len(Q)] = aucs(m, [x[2] for x in Q], [x[1] for x in Q], a.device, torch)
    print(f'  cell {d}: {n} crops read by {len(M)} readers, {time.time() - a.t0:.0f} s', flush=True)
    return P, B, np.array(g), keep


def dry_check(a, px, a2, sp, M, R, torch):
    """the same crops through read_learn3d's own crops() and its own reading lambda: crops byte-equal, AUCs equal"""
    import types, read_learn3d as RL
    ns = types.SimpleNamespace(pack=a.pack, split=a.split, ink=a.ink, n=a.n); worst = 0.
    for d in R:
        L, gl = RL.crops(ns, px, a2, d, SC, sp)
        all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and np.array_equal(x[2], y[2]) and x[3] == y[3] for x, y in zip(L, R[d][3])) or stop(f'DRY: cell {d} crops differ from read_learn3d')
        np.array_equal(gl, R[d][2]) or stop(f'DRY: cell {d} places differ')
        for k, m in M.items():
            au = lambda L, k_: np.array([G.auc(x, q[1]) for x, q in zip(np.concatenate([m(torch.from_numpy(np.stack([np.ascontiguousarray(q[k_]) for q in L[b:b + 8]]).astype(np.float32)).to(a.device)).float().cpu().numpy().reshape(-1, 128, 128) for b in range(0, len(L), 8)]), L)])
            with torch.no_grad(): e = max(np.abs(au(L, 0) - R[d][0][k]).max(), np.abs(au(L, 2) - R[d][1][k]).max())
            worst = max(worst, e); e <= 1e-6 or stop(f'DRY: {k} on cell {d}: AUC differs by {e:.2e}')
    s = L[0][0]; print(f'DRY CHECK PASSED: crops of both cells byte-equal to read_learn3d crops(), all {len(M)} readers x {a.n} crops x 2 AUCs within {worst:.1e} of its reading; crop {s.shape} {s.dtype}', flush=True)


def l3(a):
    os.path.exists(a.out) and stop('OUT exists: one reading a file'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant')
    md5(a.l3read) == READ_MD5 or stop('not L3_READ ce2028ab'); J = json.load(open(a.l3read))[SC]
    cg5, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); import torch; torch.set_num_threads(a.threads); cv2.setNumThreads(1)
    sp = json.load(open(a.split)); M = readers(a, px, a2, torch); a.t0 = time.time()
    print(f"{'DRY, MEANS NOTHING. ' if a.dry else ''}lab bench 3D READING, stage 0 (99) 1(b): today's 8 XS readers on L3_READ's crops, 0814 at {T}, {a.n} a cell, device {a.device}. Painted crops, not a result on real ink; 95 %, places and seeds.", flush=True)
    R = {d: read_cell(a, px, a2, d, sp, M, torch, a.n) for d in ('1A', '1B')}
    if a.dry: dry_check(a, px, a2, sp, M, R, torch)
    hs, gs, O, mem = [], [], {}, []
    for c, d in WAYS:
        h = [R[d][0][k] - R[d][1][k] for k in WANT[c]]; o = [R[c][0][k] - R[c][1][k] for k in WANT[c]]
        mo = [R[c][1][k] - .5 for k in WANT[c]]; mh = [R[d][1][k] - .5 for k in WANT[c]]; gh, go = R[d][2], R[c][2]
        set(go) & set(gh) and stop('a place on both sides'); mem.append(rng(mo, go)[0]); hs.append(np.stack(h)); gs.append(gh)
        O[f'{c}_on_{d}'] = dict(held=rng(h, gh), own=rng(o, go), memory=rng(mo, go), held_spots=rng(mh, gh), places=len(set(gh)), seeds=np.stack(h).mean(1).round(4).tolist())
        x = O[f'{c}_on_{d}']; print(f"  {SC} at {T:.3f}, cell {c} on {d}, {x['places']} places: held-out gain {ln(x['held'])} | own letters {ln(x['own'])} (not learning) | memory .50 {ln(x['memory'])}, held-out spots .50 {ln(x['held_spots'])} | each seed {x['seeds']}", flush=True)
    set(gs[0]) & set(gs[1]) and stop('the two directions share a place')
    v = G.add(hs, gs); w = word(v); print(f'DECIDES {SC}: {ln(v)} {w}', flush=True)
    jv, jh, jw = J[0], J[1], J[2]; d3 = (v[0] - jv, (v[0] - v[1]) - (jv - jh), (v[0] + v[1]) - (jv + jh)); dm = np.abs(np.array(mem) - np.array(J[3])).max() if len(J) > 3 else float('nan')
    ok = max(map(abs, d3)) <= TOL and w == jw
    if a.dry: print(f'DRY, MEANS NOTHING ({a.n} crops a cell): no comparison with L3_READ is made', flush=True); return
    print(f"L3_READ {ln((jv, jh))} {jw}: value {d3[0]:+.6f}, lower end {d3[1]:+.6f}, upper end {d3[2]:+.6f} (filed within {TOL}); memory by direction {dm:.6f} off; word {'same' if w == jw else 'DIFFERS'}", flush=True)
    print(('STAGE 0, LEARNED HALF: REPRODUCED. The bench\'s 3D reading gives today\'s 8 XS readers L3_READ\'s line and word.' if ok else 'STAGE 0, LEARNED HALF: NOT REPRODUCED. No 0211 version is read; the code is audited ((99) 2(d)).'), flush=True)
    np.savez(a.out[:-5] + '.npz', **{f'{x}__{d}__{k}': R[d][i][k] for d in R for i, x in ((0, 'painted'), (1, 'bare')) for k in M}, **{f'place__{d}': R[d][2] for d in R})
    json.dump(dict(decides=[*v, w], ways=O, memory=mem, l3_read=J, diff=d3, reproduced=bool(ok), device=a.device, n=a.n, sec=time.time() - a.t0,
                   code=md5(os.path.abspath(__file__)), seal=md5(a.seal), l3_read_md5=md5(a.l3read), weights={k: md5(f'{a.weights}/{k}.pt') for k in M}, frozen=T3.code()),
              open(a.out, 'w'), indent=1, default=float)
    print('saved', a.out, md5(a.out), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['l3']); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'weights', 'seal', 'l3read', 'out')]
    p.add_argument('--device', default='cpu', choices=['cpu', 'mps']); p.add_argument('--go'); p.add_argument('--n', type=int, default=320); p.add_argument('--dry', type=int, default=0); p.add_argument('--threads', type=int, default=4)
    a = p.parse_args(); a.n = a.dry or a.n; l3(a)
