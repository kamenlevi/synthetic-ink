"""lab bench, the test rules §4: R_W and R_W', reader-free, pinned before any score. rz.py's rule (plant3/rz.py 6301d1f4) at every layer offset o from round(s) + LO to round(s) + HI:
per letter, db_o = log median CT over the letter's CORE (TRATIO's regions) at layer round(s)+o - mean over its NEAR sites of the same; r_o = exp(place-weighted db_o) - 1 (read_mix.est's weighting).
No zeroing, no shaping. Window: starts at -2 .. +6; while an end value has |r| > .02, that end extends by one layer (to the volume's reach, offsets -8 .. +10 are computed).
Letter sets, unchanged from R_Z / R_Z': R_W on TR2 (i)'s 449 measured letters (rz.py's set: l4 finite in TR2_i.npz); R_W' on TRATIO's letters as lab realism's realism.py a5c7625d rz_compute
selects them (396). At each offset only letters whose layer round(s)+o lies inside the volume (0..16) contribute; counts printed.
Bridges (exact, else STOP): offsets +1..+4 reproduce RZ.npz (plant3, 2314233e) MZ / rz and RZP.npz (lab realism, 3e36e4f4) MZ / rz.
CPU, nice 17, 4 threads, no reader."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4')
LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import tr2 as T2
TR, E, np, cg5 = T2.TR, T2.E, T2.np, T2.cg5
OFFS = np.arange(-8, 11); OUT = f'{LB}/mr/out'
RZ, RZ_MD5 = f'{LB}/plant3/out/RZ.npz', '2314233e3e178e86c54a568609087ac8'; RZP, RZP_MD5 = 'LABS/LAB_REALISM_0211/out/RZP.npz', '3e36e4f48b07fb9d9187e55f4eae1de7'
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def medians(P, z, K, sel):
    rr = np.rint(np.asarray(z['surf'], float)).astype(int); MZ = np.full((len(K), 4, len(OFFS)), np.nan)
    for q in np.flatnonzero(sel):
        V = P.sv[int(z['w'][q])]; H = V.shape[1]; k = K[q]; sites = [tuple(int(v) for v in z['own'][q])] + [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
        for i, p in enumerate(sites):
            (y0, y1, x0, x1), RG, cut = TR.regions(k, p, H)
            if cut: continue
            va = np.asarray(V[:, y0:y1, x0:x1])[:, RG['CORE']]
            for j, o in enumerate(OFFS):
                zz = rr[q] + o
                if 0 <= zz < 17: MZ[q, i, j] = np.median(va[zz])
    return MZ
def profile(MZ, sel, place, tag):
    with np.errstate(all='ignore'): LM = np.log(MZ); db = LM[:, 0] - np.nanmean(LM[:, 1:], 1)
    r = {}; lines = []
    for j, o in enumerate(OFFS):
        ok = sel & np.isfinite(db[:, j])
        if ok.sum() < 20 or len(set(place[ok])) < 5: continue
        e = TR.est(db[ok, j][None], place[ok]); r[int(o)] = np.exp(e[0]) - 1; lines.append(f'  {tag} s{o:+d}: db {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] (99 %, {e[3]} places, {ok.sum()} letters) -> r {r[int(o)]:+.4f}')
    lo, hi = -2, 6
    while lo - 1 in r and abs(r[lo]) > .02: lo -= 1
    while hi + 1 in r and abs(r[hi]) > .02: hi += 1
    return r, lo, hi, db, lines
def main():
    T2.pins(); E.md5f(RZ) == RZ_MD5 or stop('RZ.npz'); E.md5f(RZP) == RZP_MD5 or stop('RZP.npz'); P = cg5.Pack(E.PACK, 0, 'train'); os.makedirs(OUT, exist_ok=True); res = {}
    # R_W: TR2 (i)'s letters (rz.py's set)
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4']); T2.no_h1([P.names[int(w)] for w in set(z['w'].tolist())])
    # R_W': TRATIO's letters, realism.py's selection
    ef, Kef = E.load_props(type('A', (), dict(out=TR.EF))); T2.no_h1([P.names[int(w)] for w in set(ef['w'].tolist())]); rr = np.rint(np.asarray(ef['surf'], float)).astype(int); selp = np.zeros(len(Kef), bool)
    for q in range(len(Kef)):
        V = P.sv[int(ef['w'][q])]; H = V.shape[1]; k = Kef[q]; own = tuple(int(v) for v in ef['own'][q]); near = [tuple(int(v) for v in p) for p in ef['near'][q] if p[0] >= 0]
        selp[q] = not ((rr[q] + T2.L4).max() > 16 or TR.regions(k, own, H)[2] or TR.masks(k)['CORE'].sum() < TR.MINPX or not [p for p in near if not TR.regions(k, p, H)[2]])
    for tag, zz, KK, ss, ref, nm in (('R_W', z, K, sel, RZ, 'TR2 (i)'), ("R_W'", ef, Kef, selp, RZP, 'TRATIO')):
        MZ = medians(P, zz, KK, ss); R = np.load(ref); j4 = [list(OFFS).index(o) for o in (1, 2, 3, 4)]
        same = np.array_equal(MZ[:, :, j4][ss], R['MZ'][ss], equal_nan=True); r, lo, hi, db, lines = profile(MZ, ss, zz['place'], tag)
        same_r = all(abs(r[o] - float(R['rz'][o - 1])) < 1e-12 for o in (1, 2, 3, 4))
        print(f'{tag} on {nm}\'s {int(ss.sum())} letters: BRIDGE s+1..s+4 medians equal {os.path.basename(ref)} exactly: {same}; r equal to its rz: {same_r}', flush=True); (same and same_r) or stop('bridge failed')
        print('\n'.join(lines)); w = [r[o] for o in range(lo, hi + 1)]
        print(f'{tag} WINDOW s{lo:+d} .. s{hi:+d} (start -2 .. +6; extended while an end |r| > .02): ' + ', '.join(f's{o:+d} {r[o]:+.4f}' for o in range(lo, hi + 1)) + f'; sum {sum(w):+.4f}', flush=True)
        print(f'{tag.replace("\'", "P")}_OFFS = {json.dumps(list(range(lo, hi + 1)))}; {tag.replace("\'", "P")} = {json.dumps([round(float(x), 4) for x in w])}', flush=True)
        res[tag] = (MZ, db, ss, np.array(list(range(lo, hi + 1))), np.array(w))
    np.savez(f'{OUT}/RW.npz', MZ=res['R_W'][0], db=res['R_W'][1], ok=res['R_W'][2], offs=res['R_W'][3], rw=res['R_W'][4], MZp=res["R_W'"][0], dbp=res["R_W'"][1], okp=res["R_W'"][2], offsp=res["R_W'"][3], rwp=res["R_W'"][4], allof=OFFS)
    print(f'saved {OUT}/RW.npz md5 {E.md5f(f"{OUT}/RW.npz")}', flush=True)
if __name__ == '__main__': main()
