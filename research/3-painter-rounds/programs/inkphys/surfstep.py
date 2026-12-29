"""lab inkphys surfstep.py: the papyrus/air step in depth on bare SV columns, against tf.py's predicted step response (sweeping r and the detector blur sD).
Blocks of B x B px (in-plane mean, cuts noise; surface relief inside a block blurs); a block is used if its 17-layer profile starts in air (first 2 layers within 6 grey of AIR) and
rises to papyrus (max - AIR >= 25) with one crossing of the half level; aligned on the first layer at or above the half level (integer, like round()).
Read out: the mean aligned profile (o = -6..+6), normalised (v - AIR) / (plateau - AIR), and the air-side undershoot (min over o <= -1 of the normalised profile).
Physics: a papyrus half-space through H (tf.psf1d, axis z), sampled with the same alignment rule on the predicted profile (phase averaged), sD and r swept.
Controls: (C) synthetic blocks = predicted step (r 1.25, sD 3) + noise at the real block sd, run through the same reader, recover the undershoot within .03 (green); (P) planted r 0.3 synthetic reads a different undershoot (red).
"""
import json, sys, os, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tf as TF

VS = TF.VS; B = 8; OFFS = np.arange(-6, 7)
CG = 'LABS/first_painters/data/cgen5/pack'; P4 = 'DISK/paris4_places/build/pack'; PLACES = 'LABS/p4build/PLACES_P4.tsv'

def read_blocks(prof, air):
    """prof: (n, 17) block profiles -> aligned normalised mean profile, n used, undershoot"""
    rows = []
    for p in prof:
        if np.abs(p[:2] - air).max() > 6: continue
        top = p.max()
        if top - air < 25: continue
        half = air + (top - air) / 2
        above = p >= half
        i = int(np.argmax(above))
        if i < 2 or above[:i].any(): continue
        if (np.diff(above.astype(int)) == 1).sum() != 1: continue
        plateau = p[i:i + 4].max()
        v = np.full(len(OFFS), np.nan)
        for j, o in enumerate(OFFS):
            if 0 <= i + o < len(p): v[j] = (p[i + o] - air) / (plateau - air)
        rows.append(v)
    if not rows: return None
    R = np.array(rows); m = np.nanmean(R, 0)
    return dict(n=len(R), mean=[round(float(x), 4) for x in m], undershoot=float(np.nanmin(m[OFFS <= -1])), under_at=int(OFFS[OFFS <= -1][np.nanargmin(m[OFFS <= -1])]),
                overshoot=float(np.nanmax(m[(OFFS >= 0) & (OFFS <= 3)])))

def predicted(S, r, sD, papyrus_um=150.0):
    """the same reader applied to the noiseless predicted step response (a papyrus layer of papyrus_um, phase averaged)"""
    x, h = TF.psf1d(S, r, 'z', sD, dx=0.25, L=1600.0)
    obj = ((x >= 0) & (x < papyrus_um)).astype(float); f = np.convolve(obj, h, mode='same') * 0.25
    out = []
    for phi in np.linspace(0, 1, 20, endpoint=False):
        zs = (np.arange(17) - 4 + phi) * VS           # surface between layer 3 and 5
        out.append(43.7 + 46.0 * np.interp(zs, x, f))
    return np.array(out)

def blocks_from(sv, t, i, air):
    a = np.asarray(sv[i]).astype(np.float32); lab = np.asarray(t[i])
    L, H, W = a.shape; hb, wb = H // B, W // B
    A = a[:, :hb * B, :wb * B].reshape(L, hb, B, wb, B).mean((2, 4)).reshape(L, -1).T
    Z = (a[:, :hb * B, :wb * B] == 0).reshape(L, hb, B, wb, B).any(axis=(0, 2, 4)).ravel()
    T = (lab[:hb * B, :wb * B] != 0).reshape(hb, B, wb, B).any(axis=(1, 3)).ravel()
    keep = ~Z & ~T
    A = A[keep]
    # both orientations of depth: papyrus may be on either side; flip so that the profile starts in air
    flip = np.abs(A[:, -2:] - air).max(1) < np.abs(A[:, :2] - air).max(1)
    A[flip] = A[flip][:, ::-1]
    return A

if __name__ == '__main__':
    od = sys.argv[1] if len(sys.argv) > 1 else 'out'; os.makedirs(od, exist_ok=True)
    S0, SP = TF.SCANS['0211'], TF.SCANS['PARIS4']; res = dict(controls={}, data={}, physics={})
    rng = np.random.default_rng(11)
    # ---- controls
    for tag, r_, sD_ in (('C_r1.25_sD3', 1.25, 3.0), ('P_r0.3_sD3', 0.3, 3.0)):
        pr = predicted(S0, r_, sD_); syn = pr[rng.integers(0, len(pr), 20000)] + rng.normal(0, 2.0, (20000, 17))
        got = read_blocks(syn, 43.7); ref = read_blocks(pr, 43.7)
        res['controls'][tag] = dict(read=got, noiseless=ref)
        print('CONTROL', tag, 'read undershoot', round(got['undershoot'], 3), 'noiseless', round(ref['undershoot'], 3), 'n', got['n'])
    c, p = res['controls']['C_r1.25_sD3'], res['controls']['P_r0.3_sD3']
    res['controls']['C_green'] = bool(abs(c['read']['undershoot'] - c['noiseless']['undershoot']) < .03)
    res['controls']['P_red'] = bool(abs(p['read']['undershoot'] - c['read']['undershoot']) > .06)
    print('C green', res['controls']['C_green'], '| P red', res['controls']['P_red'])
    # ---- physics grid
    for name, S, rr, sds in (('0211', S0, (0.3, 1.0, 1.25, 1.7), (0.0, 3.0, 6.0, 10.0, 15.0, 20.0)), ('PARIS4', SP, (0.3, 1.0, 1.65), (0.0, 1.5, 3.0, 5.0, 8.0))):
        for r_ in rr:
            for sD_ in sds:
                q = read_blocks(predicted(S, r_, sD_), 43.7); res['physics'][f'{name}_r{r_}_sD{sD_}'] = q
                if q is None: print(f'PHYS {name} r {r_} sD {sD_}: reader rejects every phase (multiple half-level crossings = strong ringing)'); continue
                print(f'PHYS {name} r {r_:.2f} sD {sD_:4.1f}: undershoot {q["undershoot"]:+.3f} at {q["under_at"]} overshoot {q["overshoot"]:.3f} | ' + ' '.join(f'{v:+.2f}' for v in q['mean']))
    # ---- data
    sv = np.load(f'{CG}/sv_0.npy', mmap_mode='r'); t = np.load(f'{CG}/t_0.npy', mmap_mode='r')
    st = json.load(open(f'{CG}/STORES.json'))['stores']; man = {w['win']: w for w in json.load(open(f'{CG}/MANIFEST_V5.json'))['windows']}
    for samp in ('PHerc0139', 'PHerc0814'):
        idx = sorted(v[1] for k, v in st.items() if v[0] == '0' and man[k]['sample'] == samp and man[k]['fold'] == 0 and man[k]['part'] == 'train')
        A = np.concatenate([blocks_from(sv, t, i, 43.7) for i in idx])
        q = read_blocks(A, 43.7); res['data'][f'TR2_{samp}'] = dict(windows=len(idx), blocks=int(len(A)), **(q or {}))
        if q: print(f'DATA {samp}: windows {len(idx)} blocks used {q["n"]} undershoot {q["undershoot"]:+.3f} at {q["under_at"]} overshoot {q["overshoot"]:.3f} | ' + ' '.join(f'{v:+.2f}' for v in q['mean']))
        # halves of windows (real vs real)
        for hname, sub in (('even', idx[0::2]), ('odd', idx[1::2])):
            qq = read_blocks(np.concatenate([blocks_from(sv, t, i, 43.7) for i in sub]), 43.7); res['data'][f'TR2_{samp}_{hname}'] = qq
            print(f'   {hname} windows: undershoot {qq["undershoot"]:+.3f} n {qq["n"]}')
    half = {r['win']: r['half'] for r in csv.DictReader(open(PLACES), delimiter='\t')}
    svp = np.load(f'{P4}/sv_0.npy', mmap_mode='r'); tp = np.load(f'{P4}/t_0.npy', mmap_mode='r'); stp = json.load(open(f'{P4}/STORES.json'))['stores']
    idxB = sorted(v[1] for k, v in stp.items() if half.get(k) == 'P4B')
    airP = json.load(open(os.path.join(od, 'NPS.json')))['P4B']['air_level_used'] if os.path.exists(os.path.join(od, 'NPS.json')) else 41.0
    A = np.concatenate([blocks_from(svp, tp, i, airP) for i in idxB[:90]])
    q = read_blocks(A, airP); res['data']['P4B'] = dict(windows=90, air=airP, blocks=int(len(A)), **(q or {}))
    if q: print(f'DATA P4B (air {airP:.1f}): blocks used {q["n"]} undershoot {q["undershoot"]:+.3f} at {q["under_at"]} overshoot {q["overshoot"]:.3f} | ' + ' '.join(f'{v:+.2f}' for v in q['mean']))
    json.dump(res, open(os.path.join(od, 'SURFSTEP.json'), 'w'), indent=1); print('wrote', os.path.join(od, 'SURFSTEP.json'))
