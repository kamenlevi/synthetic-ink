"""lab finish, report-only: finish_score.py against the painter lab's FILED step-2 scorer proof3d.py (fddc56d9) on MADE-UP scores over a MADE-UP letter structure
(no reader, no real score, no real letter list: PAIRS_P2 is not opened, so no LIST_ea1 / cross-half list is used). Every cell reads every letter (label 'SEL'),
3 cells x 4 seeds (the painter lab's test seed numbers), the design both scorers accept. Score model as test_proof3d.py's fake(): letter noise, place effect, seed offset.
Compares, per case: R, P, P - .8R, P - R (point and half-width), effective places, power (same / unrelated places), and the word: proof3d's own word against
"""
import contextlib, hashlib, io, json, os, subprocess, sys
import numpy as np
NX = 'LABS/first_painters/code/proxy4/next'; F = 'LABS/LAB_PURITY_0211/finish'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
assert md5f(f'{NX}/proof3d.py') == 'fddc56d974d5c896005980e5b3b3e774', 'proof3d.py is not the filed fddc56d9'
sys.path.insert(0, NX); import proof3d as P
out = sys.argv[1]; os.makedirs(out, exist_ok=True); PY = sys.executable; ME = md5f(f'{NX}/proof3d.py')
CE = {'0B': (111, 112, 113, 114), '1A': (121, 122, 123, 124), '1B': (131, 132, 133, 134)}
DESIGNS = {'8 places [71,25,15,12,10,6,4,3] (SEL-like, made up)': [71, 25, 15, 12, 10, 6, 4, 3], '23 places, 5-40 letters (made up)': None}
CASES = {'P = R': (.12, .12), 'P = .8 R (the edge)': (.12, .096), 'P = half of R': (.12, .06), 'P = 0, strong R': (.25, 0.), 'yardstick blind': (0., 0.)}
def w91(T, R, pw):
    """the test rules section 3's words from [P - .8R], R and power"""
    if R[1] <= .05: return "YARDSTICK TOO WEAK: can't tell"
    if T[1] > 0: return 'PARITY LINE MET (development)'
    if T[2] < 0: return 'CLEARLY BELOW 80 % OF REAL LABELS (development)'
    return "CAN'T TELL AT THIS SIZE" if pw < .5 else 'PARITY LINE NOT MET'
def short(w):
    w = w.upper(); return next((k for k in ('YARDSTICK TOO WEAK', 'PARITY LINE MET', 'CLEARLY BELOW', "CAN'T TELL AT THIS SIZE", 'PARITY LINE NOT MET') if w.startswith(k)), w)
L_ = []; say = lambda s='': (print(s), L_.append(s)); rows = []
say(f'lab finish vs proof3d.py fddc56d9 (the painter lab, filed 15:44, checked by the checker 15:47) on MADE-UP scores; finish_score.py {md5f(F + "/code/finish_score.py")}; ADDC lines compared (proof3d decides by ADDC, extended)')
for di, (dn, sizes) in enumerate(DESIGNS.items()):
    g0 = np.random.default_rng(9100 + di); sizes = sizes or list(g0.integers(5, 41, 23)); pl = [f'piece{j:02d}' for j in range(len(sizes))]; gi = np.repeat(np.arange(len(sizes)), sizes); L = len(gi)
    cls = g0.choice(3, L, p=[.4, .4, .2]); same = g0.random(L) < .5; pe = g0.normal(0, .3, len(sizes))
    say(); say(f'DESIGN {dn}: {L} letters on {len(sizes)} places, 3 cells x 4 seeds, every cell reads every letter')
    for ci, (cn, (r, q)) in enumerate(CASES.items()):
        g = np.random.default_rng(9200 + 10 * di + ci); tag = f'd{di}_c{ci}'; D = {}
        base = {c: {s: .5 + g.normal(0, .15 / 2 ** .5, (5, L)) for s in CE[c]} for c in CE}               # the letter noise is shared by P and R readers of one seed (the same crops)
        for arm, ink in (('RP', r), ('XS', q)):
            d = f'{out}/{tag}_{arm}'; os.makedirs(d, exist_ok=True); W = {}; D[arm] = {}
            for c in CE:
                for s in CE[c]:
                    n = f'T3__{arm}__{c}__s{s}'; W[n] = n; X = base[c][s].copy() + g.normal(0, .03, (5, L)); X[4] += ink * (1 + pe[gi]) + g.normal(0, .02); X = np.clip(X, 0, 1)   # GLASS33 scores are ranks in [0, 1]; the same clipped X goes to both scorers
                    np.savez(f'{d}/PROOF__{n}.npz', X=X, letter=np.arange(L), b=cls, comp=np.array(pl)[gi], set=np.array(['SEL'] * L), same=same, meta=json.dumps(dict(run=n, weights=n, pairs='x', scorer=ME, dry=True)))
                    D[arm][f'{c}:{s}'] = X
            json.dump(dict(arm=arm, weights=W, dry=True, split=''), open(f'{d}/SEAL.json', 'w'))
        res = f'{out}/{tag}_RESULT.json'; os.path.exists(res) and os.remove(res); f = io.StringIO()
        with contextlib.redirect_stdout(f): P.proof(f'{out}/{tag}_RP', f'{out}/{tag}_RP/SEAL.json', f'{out}/{tag}_XS', f'{out}/{tag}_XS/SEAL.json', res)
        open(f'{out}/{tag}_proof3d.txt', 'w').write(f.getvalue()); J = json.load(open(res))
        keys = sorted(D['RP']); V = lambda arm, v: np.array([D[arm][k][v] for k in keys])
        np.savez(f'{out}/{tag}_FINISH_IN.npz', letter=np.array([f'm{i}' for i in range(L)]), place=np.array(pl)[gi], cls=cls, scroll=np.array(['PHerc0814'] * L), P_key=np.array(keys), R_key=np.array(keys),
                 P_paste=V('XS', 4), P_seam=V('XS', 3), R_paste=V('RP', 4), R_seam=V('RP', 3), P_seen=np.zeros((len(keys), L), bool), R_seen=np.zeros((len(keys), L), bool),
                 meta=np.array(json.dumps(dict(family='MADE-UP cross-check with proof3d', m_px=8, dry=True))))
        r_ = subprocess.run(['nice', '-n', '17', 'taskpolicy', '-b', PY, '-I', '-B', f'{F}/code/finish_score.py', f'{out}/{tag}_FINISH_IN.npz', f'{F}/dry/away_synth/DECLARE.json', f'{out}/{tag}_OUT', '--dry'], capture_output=True, text=True)
        assert r_.returncode == 0, r_.stderr[-800:]
        Qo = json.load(open(f'{out}/{tag}_OUT.json')); O = Qo['blocks']['PHerc0814']['places']; A = O['addc']['ADDC']
        hw = lambda x: (x[2] - x[1]) / 2; pr = lambda x: (x[0], x[1] - x[0] if len(x) > 1 else np.nan)
        cmp_ = dict(R=(A['R'], J['R']), P=(A['P'], J['P']), T=(A['P_minus_08R'], J['parity']['pooled']), D=(A['P_minus_R'], J['diff']))
        dpt = max(abs(a[0] - b[0]) for a, b in cmp_.values()); rel = {k: hw(a) / b[1] - 1 for k, (a, b) in cmp_.items()}
        w_mine = w91(A['P_minus_08R'], A['R'], min(A['power']['same_places'], A['power']['unrelated_places'])); w_p3 = J['word']; agree = short(w_mine) == short(w_p3)
        row = dict(design=dn, case=cn, points_maxdiff=dpt, halfwidth_rel={k: round(v, 4) for k, v in rel.items()}, eff=(O['addc']['places'], J['R'][2]),
                   power_finish=(A['power']['same_places'], A['power']['unrelated_places']), power_proof3d=tuple(J['power']), word_proof3d=w_p3, word91_finish=w_mine, word85_finish=Qo['word'], agree=agree,
                   finish=dict(R=A['R'], T=A['P_minus_08R']), proof3d=dict(R=J['R'], T=J['parity']['pooled'])); rows.append(row)
        say(f"  {cn:22s} points max |diff| {dpt:.1e}; half-width finish/proof3d - 1: R {rel['R']:+.3f} P {rel['P']:+.3f} P-.8R {rel['T']:+.3f} P-R {rel['D']:+.3f}; eff places {O['addc']['places']:.2f} / {J['R'][2]:.2f}; "
            f"power {100 * A['power']['same_places']:.0f}/{100 * A['power']['unrelated_places']:.0f} % vs {100 * J['power'][0]:.0f}/{100 * J['power'][1]:.0f} %")
        say(f"  {'':22s} R finish {A['R'][0]:+.3f} [{A['R'][1]:+.3f}, {A['R'][2]:+.3f}] | proof3d {J['R'][0]:+.3f} [{J['R'][0] - J['R'][1]:+.3f}, {J['R'][0] + J['R'][1]:+.3f}];  P-.8R finish {A['P_minus_08R'][0]:+.3f} [{A['P_minus_08R'][1]:+.3f}, {A['P_minus_08R'][2]:+.3f}] | proof3d {J['parity']['pooled'][0]:+.3f} [{J['parity']['pooled'][0] - J['parity']['pooled'][1]:+.3f}, {J['parity']['pooled'][0] + J['parity']['pooled'][1]:+.3f}]")
        say(f"  {'':22s} WORD proof3d: '{short(w_p3)}' | (91) word from finish ADDC: '{short(w_mine)}' -> {'AGREE' if agree else 'DIFFER'}  (finish's (85) word, ADD decides by default: '{Qo['word']}')")
say(); n_ok = sum(r['agree'] for r in rows); mx = max(r['points_maxdiff'] for r in rows); mr = max(abs(v) for r in rows for v in r['halfwidth_rel'].values())
say(f'SUMMARY: words agree in {n_ok} / {len(rows)} cases; points max |diff| {mx:.1e}; half-widths within {100 * mr:.1f} % (proof3d estimates the place variance from 4,000 multinomial redraws, finish / rule59 in closed form)')
open(f'{out}/CROSS_PROOF3D.txt', 'w').write('\n'.join(L_) + '\n'); json.dump(rows, open(f'{out}/CROSS_PROOF3D.json', 'w'), indent=1, default=float)
