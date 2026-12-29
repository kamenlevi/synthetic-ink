"""lab finish dry inputs S1-S8: synthetic readers on the REAL letter / place / class structure of lab halo's 1A + 1B PHerc0814 letters that have
lab place spots (training halves; no scores of any real reader are used). Every case is a FINISH_IN.npz + DECLARE.json for finish_score.py --dry.
"""
import hashlib, json, os, sys
import numpy as np
H, L, INK = 'LABS/LAB_HALO_0211/runs', 'LABS/LAB_HALO_0211/place/runs', 'DISK/prizes_renders/the painter lab/a3main'
def letters():
    o = []
    for c in ('1A', '1B'):
        Z = np.load(f'{H}/halo_{c}.npz'); P = np.load(f'{L}/place_{c}.npz'); I = np.load(f'{INK}/ink_{c}/ITEMS3_{c}.npz')['items']
        assert (P['letter_item'] == Z['item']).all(); k = (Z['scroll'].astype(str) == 'PHerc0814') & ~np.isnan(P['IF'][:, 0])
        for j in np.flatnonzero(k): o.append((f'{c}:{int(Z["item"][j])}', f'{c} {Z["place"][j]}', int(I[int(Z['item'][j])][0]), 'PHerc0814', c))
    return o
def case(LT, mu, sp, sl, sr, P, seed, cells=('1A', '1B'), nseed=3):
    r = np.random.default_rng(seed); n = len(LT); pl = np.array([x[1] for x in LT]); up = sorted(set(pl)); u = dict(zip(up, r.normal(0, sp, len(up))))
    tau = mu + np.array([u[p] for p in pl]) + r.normal(0, sl, n); keys = [f'{c}:{s}' for c in cells for s in range(1, nseed + 1)]; cell = np.array([x[4] for x in LT])
    def group(eff):
        seam = np.clip(r.normal(.5, .05, (len(keys), n)), 0, 1); paste = np.clip(seam + eff, 0, 1); own = np.array([[k.split(':')[0] == c for c in cell] for k in keys])
        return np.where(own, paste, np.nan), np.where(own, seam, np.nan)
    Rv = tau[None] + r.normal(0, sr, (len(keys), n)); Rp, Rs = group(Rv)
    if P == 'same': Pp, Ps = Rp.copy(), Rs.copy()
    elif P == 'zero': Ps = Rs.copy(); Pp = Ps.copy()
    elif P == 'truth': Pp, Ps = group(tau[None] + r.normal(0, sr, (len(keys), n)))
    return dict(letter=np.array([x[0] for x in LT]), place=pl, cls=np.array([x[2] for x in LT]), scroll=np.array([x[3] for x in LT]), P_key=np.array(keys), R_key=np.array(keys),
                P_paste=Pp, P_seam=Ps, R_paste=Rp, R_seam=Rs, P_seen=np.zeros(Pp.shape, bool), R_seen=np.zeros(Rp.shape, bool),
                meta=np.array(json.dumps(dict(family='SYNTHETIC', m_px=8, dry=True, mu=mu, sd_place=sp, sd_letter=sl, sd_reader=sr, P=P, seed=seed))))
if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    FIX = os.path.abspath(os.path.join(out, 'FIXTURE_SOURCE.txt')); open(FIX, 'w').write('SYNTHETIC FIXTURE: not a filing. Named as the cue / strength source of the dry synthetic declares only, so the scorer\'s path + md5 check is exercised.\n')
    FIXS = FIX + ' ' + hashlib.md5(open(FIX, 'rb').read()).hexdigest()[:8]; LT = letters(); print(len(LT), 'letters,', len({x[1] for x in LT}), 'places, classes (ITEMS3 col 0 = bin)', np.bincount([x[2] for x in LT], minlength=3).tolist())
    base = dict(weighting='places', tier='development', family='SYNTHETIC (dry)', letters='lab halo 1A+1B PHerc0814 training-half letters with lab place spots; synthetic readers', m_px=8,
                cue=dict(due=True, name='synthetic cue (fixture)', gain=.10, cue_gain=.02, source=FIXS), strength=dict(lab_scale='unplaced', learned_at_0211='unread', source='LABS/LAB_SCALE_0211/SCALE_RESULT_45b2aeee.txt 45b2aeee (lab scale 12:33; same placement in SCALE_RESULT.txt 94a7f95a): cannot place 0211 firmly'))
    C = {'S1_GOOD': (.15, .03, .08, .03, 'same', {}), 'S2_BAD': (.15, .03, .08, .03, 'zero', {}), 'S3_WEAK': (.03, .03, .08, .03, 'same', {}),
         'S4_SMALL': (.10, .08, .15, .03, 'zero', {}), 'S5_CUE': (.15, .03, .08, .03, 'same', dict(cue=dict(due=True, name='seam', gain=.10, cue_gain=.06, source=FIXS))),
         'S6_STRENGTH': (.15, .03, .08, .03, 'same', dict(strength=dict(lab_scale='below', learned_at_0211='not LEARNED', source=FIXS))),
         'S7_TRUTH': (.15, .03, .08, .03, 'truth', {}), 'S8_OPEN': (.15, .03, .08, .03, 'same', dict(cue=None))}
    for i, (k, (mu, sp, sl, sr, P, d)) in enumerate(C.items()):
        np.savez(f'{out}/{k}.npz', **case(LT, mu, sp, sl, sr, P, 8600 + (i if k not in ('S5_CUE', 'S6_STRENGTH', 'S8_OPEN') else 0)))
        dc = base | d; dc = {a: b for a, b in dc.items() if b is not None}; json.dump(dc, open(f'{out}/{k}.declare.json', 'w'), indent=1)
    np.savez(f'{out}/S2B_BAD_STRONG.npz', **case(LT, .25, .03, .08, .03, 'zero', 8611)); json.dump(base, open(f'{out}/S2B_BAD_STRONG.declare.json', 'w'), indent=1)   # added 15:09, after S2's word was seen (PREREG amendment 3)
    print('written', list(C) + ['S2B_BAD_STRONG'])
