"""find_broken.py SIDE K1: which painted letter changes no pixel? ONE build (as tests/identity_v7.py), spent draws k 100000..K1-1, even places only, 7 painters in turn. Diagnosis only: counts and numbers of the painted crop, nothing graded, no real letter opened."""
import sys, os, csv, json, hashlib; s, K1 = sys.argv[1], int(sys.argv[2]); T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np
v7 = DM.dv; os.path.dirname(os.path.abspath(v7.__file__)) == H or sys.exit('wrong dv.py')
pl = {r['win']: r['place'] for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}; even = lambda w: w in pl and int(hashlib.md5((pl[w] + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
P = DM.Painter(s, f'{H}/dials/DIALS_{s}_v4ro1.json'); D4 = dict(P.Don); ink = P.ink; cg = lambda nm: json.load(open(f'{H}/dials/DIALS_{s}_{nm}.json'))['dials']
W = np.load(f'{H}/out/WEIGHTS_{s}.npz'); wt = dict(zip(W['comp'].tolist(), W['w'].tolist())); ids = np.r_[ink.I[:, 2], v7.NEWID + np.arange(len(np.load(f'{H}/out/NEW.npz')['meta']))]
VER = [('v7wt', cg('v7wt')), ('v7new', cg('v7new')), ('v7turn', cg('v7turn')), ('v6apart', dict(D4, Ct=1, Nb=2)), ('v4ro1', D4), ('Round2 (all off)', {})]; out = {}
for nm, d in VER:
    v7.install(P.pool, ink, P.px, P.X15, dict(v7.OFF, **d)); rows = []
    for k in range(100000, K1):
        for i in (0, 1):
            e = P.pair(k, i)
            if not even(str(e['w'])): continue
            q = e['dv']; B = np.asarray(e['B']).astype(int)
            for vw, K, m, u, Da, sf, it, kk, src, tr, cls in (('a', e['Ka'], e['ma'], e['ua'], e['Ea'], e['s'], q['ia'], q['ka'], int(e['i']), q['tra'], 0), ('b', e['Kb'], e['mb'], e['ub'], e['Eb'], e['sb'], q['jb'], q['kb'], int(e['key'][0]), q['trb'], 1)):
                K = np.asarray(K, bool); ch = np.asarray(u).astype(int) != B; kv = kk if kk is not None else (float(np.asarray(Da)[:, K].sum(0).mean()) if K.any() else np.nan)
                r = dict(k=k, i=i, view=vw, s=int(sf), strength=float(kv), px=int(K.sum()), changed=int(ch.sum()), changed_on_letter=int(ch[:, K].any(0).sum()), max_paint=float(np.abs(Da).max()), sum_paint=float(np.asarray(Da)[:, K].sum(0).mean()), item=int(it), comp=int(ids[it]), added=int(it) >= len(ink.lab), weight=float(wt.get(int(ids[it]), np.nan)), cls=(int(q['cls'][cls]) if q['cls'] else None), src=src, src_scroll=str(ink.sc[src]), host=str(e['w']), tr=tr); rows.append(r)
                if (r['changed'] == 0 and sf >= 0) or not np.isfinite(kv): print('  HIT', nm, json.dumps(r, default=float), '| papyrus under the letter: mean', round(float(B[:, K].mean()), 1), 'per layer', np.round(B[:, K].mean(1), 0).astype(int).tolist(), flush=True)
    st = np.array([r['strength'] for r in rows]); fr = np.array([r['changed_on_letter'] / max(r['px'], 1) for r in rows]); n = len(rows); out[nm] = rows
    print(f'{s} {nm}: {n} letters; no pixel changed {sum(r["changed"] == 0 for r in rows)}; none on the letter itself {int((fr == 0).sum())}; under 10 % of the letter {int((fr < .1).sum())}, under 50 % {int((fr < .5).sum())}; no surface {sum(r["s"] < 0 for r in rows)}; strength <= 0: {int((st <= 0).sum())}, < .05: {int((st < .05).sum())}, quantiles 0 1 5 25 50 %', np.round(np.nanquantile(st, [0, .01, .05, .25, .5]), 4).tolist(), flush=True)
json.dump(out, open(f'{T}/BROKEN_{s}.json', 'w'), default=float)
