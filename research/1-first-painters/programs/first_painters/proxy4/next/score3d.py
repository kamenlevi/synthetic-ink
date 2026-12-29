"""
  seal  WEIGHTS SEAL.json ARM[,ARM..] SEEDS_A_CELL      every weight file of these arms x 4 cells x the first SEEDS_A_CELL seeds of that cell against its own record; writes their md5s once. Refuses if one is missing, dry, of another length, code, split, net or card kind, or if the seal exists
  sel33 PACK SPLIT3 LIST_ea1.json WEIGHTS SEAL.json OUT --device D [--go FILE] [--dry --limit K]      real readers RP and RP25 ONLY, on the 33 selection windows. A paint arm in the seal is refused BY NAME: no paint-arm reader sees a real letter before look 1
  floor OUT LIST_ea1.json SEAL.json       RP pooled, AUC minus measured chance, 97.5 % ends by rule59.py's ADDC bound (the judge (59): places and each cell's own seeds), unchanged; ADD is printed beside it. ADDC DECIDES: each cell has its own seed numbers and every random stream comes from the run's own seed (the checker checks this for the filing; if it does not hold, ADD decides and this line is changed before any score). FLOOR MET if the lower end is above 0, else NO V2 LOOK. Scores made with another window list, another version of this file or a dry run are refused. RP25, RP - RP25, per scroll: report-only
  v2    refuses here: look 1 gets its own filed file; it needs the seal of ALL arms, the drop list and the claim list by md5, and the checker's line."""
import argparse, glob, io, json, os, sys, time, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, train3d as T, screen2d as S, stem3, rule59 as R59; A, M = T.A, T.M; REAL = ('RP', 'RP25')
def stop(x): sys.exit('REFUSED: ' + x)
def want(arms, seeds): return [f'T3__{a}__{c}__s{s}' for a in arms for c in A.CELLS for s in T.SEEDS[c][:seeds]]
def seal(w, out, arms, seeds):
    arms, seeds = arms.split(','), int(seeds); 2 <= seeds <= 5 or stop('seeds'); R, one = {}, set(); os.path.exists(out) and stop('a seal exists already'); set(arms) <= set(T.ARMS) or stop('unknown arm')
    for n in want(arms, seeds):
        f = f'{w}/{n}'; os.path.exists(f + '.json') and os.path.exists(f + '.pt') or stop(f'{n} is missing'); J = json.load(open(f + '.json')); (f"T3__{J['arm']}__{J['cell']}__s{J['seed']}", J['net']) == (n, T.NET) and A.md5f(f + '.pt') == J['weights'] or stop(f'{n}: record and weights differ'); R[n] = J['weights']; one.add(json.dumps([J['code'], J['split'], J['steps'], J['dry'], J['device'], J['gpu'], J['torch'], J['precision']], sort_keys=True))
    len(one) == 1 or stop('runs differ in code, split, length, card, torch or precision'); q = json.loads(one.pop()); json.dump(dict(arms=arms, seeds=seeds, weights=R, code=q[0], split=q[1], steps=q[2], dry=q[3], made=[q[4], q[5], q[6]], when=time.strftime('%F %T')), open(out, 'w'), indent=1); print('LIST_ec5', len(R), 'weights', A.md5f(out), 'DRY' if q[3] else '')
def sel33(a):
    Z = json.load(open(a.seal)); bad = [x for x in Z['arms'] if x not in REAL]; bad and stop(f'{bad} painted: no paint-arm reader is scored on real letters before look 1 (filed (71))'); Z['dry'] and not a.dry and stop('a dry seal'); a.dry or Z['steps'] == T.STEPS or stop('not the filed length'); a.device != 'mps' or a.go and os.path.exists(a.go) or stop('no gpuq grant'); {f: A.md5f(f'{H}/{f}') for f in T.FILES} == {f: Z['code'][f] for f in T.FILES} or stop('other code than the runs')
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); stem3.full_precision(); import torch; torch.set_num_threads(2); J = S.real3.sel(a.sel); D = S.Sel(a.pack, J); TE = A.units(px, D, D.names); cm = sorted(set(D.seg.values())); os.makedirs(a.out, exist_ok=True); SP = json.load(open(a.split)); A.md5f(a.split) == Z['split'] or stop('other split')
    for n, h in Z['weights'].items():
        fp = f'{a.out}/SEL__{n}.zip'; c = n.split('__')[2]
        if os.path.exists(fp): print('done already', n); continue
        set(SP['cells'][c]['train']) & set(D.names) and stop('a scored window is in training'); A.md5f(f'{a.weights}/{n}.pt') == h or stop(f'{n} is not the sealed weight'); t = time.time(); m = px.build_net(a2.NETS[T.NET]); m.load_state_dict(torch.load(f'{a.weights}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); px.GROUP.clear(); px.GROUP.update({g: g for g in cm})
        R = run.evaluate(a2.Reader(D, m, a.device), c, dict(split=dict(cells={c: dict(test_segs=cm)})), D, TE, {}, a.limit)[0]; b = io.BytesIO(); np.savez_compressed(b, meta=json.dumps(dict(run=n, weights=h, sel=A.md5f(a.sel), scorer=A.md5f(os.path.abspath(__file__)), dry=a.dry)), **R)
        with zipfile.ZipFile(fp + '.tmp', 'w') as z: z.writestr(f'{n}.npz', b.getvalue())
        os.replace(fp + '.tmp', fp); print(f'scored {n} in {time.time() - t:.0f} s, sealed, md5 {A.md5f(fp)}', flush=True)
def tables(out, J, Z, sel, keep=None):
    """-> rule59 tables of RP and RP25 over the same letters: X[arm] (cells, seeds, places, 3), N (places, 3)"""
    px = A.frozen()[1]; P = sorted({q['comp'] for q in J['windows'].values()}); X, ref = {}, None
    for arm in REAL:
        o = []
        for c in A.CELLS:
            for s in T.SEEDS[c][:Z['seeds']]:
                n = f'T3__{arm}__{c}__s{s}'; z = np.load(io.BytesIO(zipfile.ZipFile(f'{out}/SEL__{n}.zip').read(f'{n}.npz'))); e = json.loads(str(z['meta'])); e['weights'] == Z['weights'][n] or stop(f'{n}: score of another weight'); e['sel'] == sel or stop(f'{n}: scored on another window list'); e['dry'] == Z['dry'] or stop(f'{n}: dry score in a real reading, or the other way round'); e['scorer'] == A.md5f(os.path.abspath(__file__)) or stop(f'{n}: scored by another version of this file'); w = np.array([str(x) for x in z['wins']])[z['u_win']]; b = (z['u_tmed'] >= px.CUTS[0]).astype(int) + (z['u_tmed'] >= px.CUTS[1]); q = (w.tolist(), b.tolist()); ref = ref or q; q == ref or stop('other letters'); ok = np.array([keep is None or J['windows'][x]['sample'] == keep for x in w]); v, N = R59.table((z['u_auc'] - z['u_auc0'])[ok], np.array([P.index(J['windows'][x]['comp']) for x in w])[ok], b[ok], len(P)); o.append(v)
        X[arm] = np.array(o).reshape(len(A.CELLS), Z['seeds'], len(P), 3)
    g = N.sum(1) > 0; return {k: v[:, :, g] for k, v in X.items()}, N[g]
def floor(out, sel, sl):
    J, Z = S.real3.sel(sel), json.load(open(sl)); set(Z['arms']) == set(REAL) or stop('the floor takes RP and RP25, nothing else'); X, N = tables(out, J, Z, A.md5f(sel)); R = R59.Rule(X, N); f = lambda z: f"{100 * z['v']:+.1f} [{100 * (z['v'] - z['addc']):+.1f}, {100 * (z['v'] + z['addc']):+.1f}] (ADD: {100 * (z['v'] - z['add']):+.1f}, {100 * (z['v'] + z['add']):+.1f})"; r = R.bound('RP', lv=.975); print(f"{'DRY, NOT A RESULT. ' if Z['dry'] else ''}FLOOR (filed (71)): RP on the 33 selection windows, {int(N.sum())} letters on {len(N)} places, {Z['seeds']} seeds x 4 cells, points over measured chance, 97.5 % ends: {f(r)}:", 'FLOOR MET' if r['v'] - r['addc'] > 0 else 'NO V2 LOOK: cause first, any fix is a new filing'); print('  report-only: RP25', f(R.bound('RP25', lv=.975)), '| RP - RP25', f(R.bound('RP', 'RP25', lv=.975)), "| this can't show that the even cut does no harm")
    for sc in sorted({q['sample'] for q in J['windows'].values()}):
        X, N = tables(out, J, Z, A.md5f(sel), sc); print(f'  report-only, {sc}: {int(N.sum())} letters on {len(N)} places:', f(R59.Rule(X, N).bound('RP', lv=.975)) if len(N) >= 5 and (N.sum(0) > 0).all() else 'too few places or a strength class missing')
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'seal': seal(*sys.argv[2:6])
    elif c == 'floor': floor(*sys.argv[2:5])
    elif c == 'sel33': p = argparse.ArgumentParser(); p.add_argument('cmd'); [p.add_argument(x) for x in ('pack', 'split', 'sel', 'weights', 'seal', 'out')]; p.add_argument('--device', required=True, choices=['cpu', 'mps', 'cuda']); p.add_argument('--go'); p.add_argument('--dry', action='store_true'); p.add_argument('--limit', type=int); sel33(p.parse_args())
    else: stop('look 1 at V2 has its own filed scorer; this file never opens V2')
