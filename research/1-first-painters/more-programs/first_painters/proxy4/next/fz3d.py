"""DO REAL-LABEL READERS STILL READ REAL 0814 INK WHEN THEIR WHOLE-CROP NORMALISATION IS FIXED? (PF0_FROZEN.md.) Scorer = proof3d.py fddc56d9 byte for byte, its versions and statistics; readers RP 1B only (RP_SEAL_1B.json = those four lines of RP_SEAL.json), letters = the 404 of 1A's half in PAIRS_P2 without the 16 seen in a rehearsal (FZ_SEEN16.json); only px.infer runs inside edges3d.Frozen.
Fixed numbers: mean and variance per channel of each InstanceNorm3d, averaged over the middle 576 tiles of 0814's windows in the reader's OWN training list: the 24 with the most papyrus there, all over 30 % (label-free), so nothing of the scored windows goes in.
  score PACK PAIRS_P2 SPLIT3 WEIGHTS RP_SEAL OUT --device D [--go F] [--limit N] [--dry]     real-label readers only; names and times
  read OUT_FROZEN OUT_USUAL RP_SEAL RESULT.json      once. DECIDES: OWN MINUS FILL = the letter's crop minus the same crop with the letter's area filled from bare papyrus of its window (same-window letters), places, 97.5 % ends:
    FROZEN READS INK = its own lower end above 0 | LOSES = upper end of (frozen - usual) below 0 | NO WORSE = its lower end above -.02 | else OPEN. Beside, report-only: INK AWAY FROM PLACE, FILL ALONE, for both."""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, proof3d as R3, edges3d as E; A, T3, cg5, stop = R3.A, R3.T3, R3.cg5, R3.stop
R3.READS = dict(SEL=(), H1A=('1B',), H1B=()); R3.LINES['OWN MINUS FILL'] = ('own', 'ownfill', 1)          # the checker, 19:21: only 1B's readers, only 1A's half
def key(m): return round(sum(float(p.detach().cpu().double().sum()) for p in list(m.parameters())[:6]), 8)
def fixed(a):
    """{key of a reader: its fixed numbers}"""
    import torch; cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision(); Z = json.load(open(a.seal)); (Z.get('arms') or [Z.get('arm')]) == ['RP'] or stop('real-label readers only'); SP = json.load(open(a.split)); PK = {f: cg5.Pack(a.pack, f, 'train') for f in (0, 1)}; F = {}
    for n in Z['weights']:
        c = n.split('__')[2]; tr = set(SP['cells'][c]['train']); W = [(f, w) for f, P in PK.items() for w in range(len(P.names)) if P.w[w]['sample'] == 'PHerc0814' and P.names[w] in tr]; s = (slice(224, 800),) * 2; W = sorted(W, key=lambda q: (-np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[s].mean(), q)); W = [q for q in W if np.asarray(PK[q[0]].pap[q[1]]).astype(bool)[s].mean() > .3][:24]; len(W) >= 5 or stop(f'{c}: only {len(W)} windows'); m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to('cpu' if a.device == 'cpu' else a.device).eval()
        with E.Frozen(m) as rec:
            for f, w in (W[:2] if a.dry else W): v = np.array(PK[f].sv[w])[(slice(None),) + s]; p = np.asarray(PK[f].pap[w]).astype(bool)[s]; OLD(m, v, (float(v[:, p].mean()), float(v[:, p].std())), a.device)
        F[key(m)] = rec.mean(); print(f'fixed numbers for {n} from {len(W[:2] if a.dry else W)} windows', flush=True)
    len(F) == len(Z['weights']) or stop('two readers share a key'); return F
def main_score(argv):
    import argparse; p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'pairs', 'split', 'weights', 'seal', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps']); p.add_argument('--dev'); p.add_argument('--go'); p.add_argument('--limit', type=int); p.add_argument('--dry', action='store_true'); a = p.parse_args(argv); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); a.dev and stop('no paint readers here'); global OLD; px = A.frozen()[1]; OLD = px.infer; F = fixed(a)
    def infer(m, x, st, device='cpu'):
        with E.Frozen(m, F[key(m)]): return OLD(m, x, st, device)
    px.infer = infer; A.frozen()[1] is px or stop('px was loaded twice, the patch would not hold'); R3.score(a); json.dump(dict(scorer=A.md5f(os.path.abspath(R3.__file__)), wrapper=A.md5f(os.path.abspath(__file__)), frozen=A.md5f(os.path.abspath(E.__file__)), dry=a.dry), open(f'{a.out}/FROZEN.json', 'w'))
def read(fz, us, seal, res):
    SEEN = json.load(open(f'{os.path.dirname(os.path.dirname(os.path.dirname(H)))}/data/teach/FZ_SEEN16.json'))['letters']
    os.path.exists(res) and stop('read once already'); J = json.load(open(f'{fz}/FROZEN.json')); J['wrapper'] == A.md5f(os.path.abspath(__file__)) or stop('scores of another wrapper'); X, U = R3.load(fz, seal), R3.load(us, seal); D = {}
    for c in U:
        for s in U[c]: x, u = X[c][s], U[c][s]; u = {k: (v[:, u['set'] == 'H1A'] if k == 'X' else v[u['set'] == 'H1A'] if v.ndim else v) for k, v in u.items()}; u = u if not J['dry'] else {k: (v[:, np.isin(u['letter'], x['letter'])] if k == 'X' else v[np.isin(u['letter'], x['letter'])] if v.ndim else v) for k, v in u.items()}; o = np.argsort(x['letter']); q = np.argsort(u['letter']); x, u = ({k: (v[:, e] if k == 'X' else v[e] if v.ndim else v) for k, v in z.items()} for z, e in ((x, o), (u, q))); np.array_equal(x['letter'], u['letter']) and (x['comp'] == u['comp']).all() or stop('other letters'); g = ~np.isin(x['letter'], SEEN) if not J['dry'] else np.ones(len(x['letter']), bool); x, u = ({k: (v[:, g] if k == 'X' else v[g] if v.ndim else v) for k, v in z.items()} for z in (x, u)); X[c][s], U[c][s] = x, u; D.setdefault(c, {})[s] = dict(u, X=x['X'] - u['X'])
    print(f"{'DRY, MEANS NOTHING. ' if J['dry'] else ''}FIXED AGAINST USUAL NORMALISATION, real-label readers, cells {sorted(U)}, real 0814 letters; 97.5 % ends. {R3.TAG}"); O = {}
    for l in ('OWN MINUS FILL', 'INK AWAY FROM PLACE', 'FILL ALONE'):
        for t, Q in (('usual', U), ('fixed', X), ('fixed - usual', D)): p, N, d = R3.table(Q, l); r = R3.est(N, d); O[f'{l} | {t}'] = r[:3]; print(f"  {l}, {t}: {int(N.sum())} letters, {len(p)} places: {R3.ln(r)}{'' if l.startswith('OWN') else '  (report-only)'}")
    f, d = O['OWN MINUS FILL | fixed'], O['OWN MINUS FILL | fixed - usual']; O['words'] = ['FROZEN READS INK' if f[0] - f[1] > 0 else 'NOT SHOWN TO READ INK', 'LOSES' if d[0] + d[1] < 0 else 'NO WORSE' if d[0] - d[1] > -.02 else 'OPEN']; print('  WORDS:', ' | '.join(O['words'])); json.dump(O | dict(code=J, dry=J['dry']), open(res, 'w'), indent=1)
if __name__ == '__main__': main_score(sys.argv[2:]) if sys.argv[1] == 'score' else read(*sys.argv[2:6]) if sys.argv[1] == 'read' else stop('score or read')
