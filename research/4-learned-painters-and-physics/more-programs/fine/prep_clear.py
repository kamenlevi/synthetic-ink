"""lab fine prep_clear.py: CLEAR ink pieces (CLEAR_LIST_<side>.tsv, md5-checked) and 3 bare spots of the same shape, same window. NOT RUN before the judge's yes: needs the file fine/EXT_YES_CLEAR.txt.
A clear piece is far bigger than a crop (median 14 000 px), so one letter = the piece inside a 64 x 64 box centred on a random stroke px; up to 3 boxes a piece, 64 px or more apart. K = that part; hide / other as in prep_f.
"""
import sys, json, csv, hashlib; sys.path.insert(0, 'LABS/fine/code'); from prep_f import *
ROOT = 'LABS/fine'; LISTS = dict(A='f7524c65d22868e992fa77a9c95bc53a', B='33c677aac04a26f9618c3bb4bc3a4200'); H32 = 32; PER = 3
def boxes(k, g, H, W):
    """up to PER stroke px, 64 px apart (Chebyshev), crop inside the window"""
    q = np.argwhere(k); q = q[(q[:, 0] >= C) & (q[:, 0] <= H - C) & (q[:, 1] >= C) & (q[:, 1] <= W - C)]; o = []
    for p in q[g.permutation(len(q))[:400]]:
        if all(max(abs(p - r)) >= 64 for r in o): o.append(p)
        if len(o) == PER: break
    return o
def spots(free, near, cy, cx, g):
    H, W = free.shape; F = cv2.erode(free.astype(np.uint8), near.astype(np.uint8), anchor=(C, C), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool); F[:C] = 0; F[H - C + 1:] = 0; F[:, :C] = 0; F[:, W - C + 1:] = 0; q = np.argwhere(F)
    if not len(q): return []
    d = np.maximum(abs(q[:, 0] - cy), abs(q[:, 1] - cx)); used = [tuple(q[np.argmin(d + g.random(len(d)))])]
    for _ in range(2):
        e = np.min([np.maximum(abs(q[:, 0] - y), abs(q[:, 1] - x)) for y, x in used], 0); o = np.flatnonzero(e >= 32)
        if not len(o): break
        used.append(tuple(q[g.choice(o)]))
    return used
def pieces(v, t, Pp, rows_, wi, side):
    """-> list of (crops, K, hide, other, t, centre + spots, row)"""
    lab, _ = ndi.label((t >= 128) & Pp); vz = (v == 0).mean(0); free = ~(t >= 64) & Pp & (vz < .5); H, W = t.shape; out = []; drop = dict(empty=0, thin=0, no_bare=0)
    for r in rows_:
        c = lab[int(r['y']), int(r['x'])]; k = lab == c; c > 0 and int(k.sum()) == int(r['area']) or stop('clear piece not found again'); g = np.random.default_rng([891000, ord(side), wi, int(r['area'])])
        for cy, cx in boxes(k, g, H, W):
            s0 = (slice(cy - C, cy + C), slice(cx - C, cx + C)); K = k[s0].copy(); K[:C - H32] = 0; K[C + H32:] = 0; K[:, :C - H32] = 0; K[:, C + H32:] = 0
            if K.sum() < 120: drop['thin'] += 1; continue
            if vz[s0][K].mean() >= .01: drop['empty'] += 1; continue
            near = sdist(K) <= REACH; u = spots(free, near, cy, cx, g)
            if len(u) < 3: drop['no_bare'] += 1; continue
            sl = [s0] + [(slice(y - C, y + C), slice(x - C, x + C)) for y, x in u]; assert all(free[z][near].all() for z in sl[1:])
            out.append((np.stack([v[(slice(None),) + z] for z in sl]), K, np.stack([(t[z] >= 64) | ~Pp[z] for z in sl]), ndi.binary_dilation((t[s0] >= 64) & ~K, iterations=1), t[s0], [(cy, cx)] + [tuple(int(a) for a in q) for q in u], r))
    return out, drop
def main(side):
    os.path.exists(f'{ROOT}/EXT_YES_CLEAR.txt') or stop("no the judge yes on file"); f = f'{ROOT}/CLEAR_LIST_{side}.tsv'; hashlib.md5(open(f, 'rb').read()).hexdigest() == LISTS[side] or stop('list md5'); R = list(csv.DictReader(open(f), delimiter='\t')); ok = {r['window'] for r in donors(side)}; {r['window'] for r in R} <= ok or stop('window not on the donor list')
    kit = f'{KITS}/{SIDE[side][0]}'; st = json.load(open(f'{kit}/STORES.json'))['stores']; sv, T, PB = (rows(f'{kit}/{n}_0.npy') for n in ('sv', 't', 'pap')); raw = open(f'{OUT}/F_clear{side}.bin', 'wb'); A = []; D = {}
    for wi, w in enumerate(sorted({r['window'] for r in R})):
        i = st[w][1]; t = T(i); Pp = np.unpackbits(PB(i), axis=-1).astype(bool)[:, :t.shape[1]]; o, d = pieces(sv(i), t, Pp, [r for r in R if r['window'] == w], wi, side)
        for q in o: raw.write(q[0].tobytes()); A.append(q[1:])
        D = {k: D.get(k, 0) + n for k, n in d.items()}
    raw.close(); pack(f'{OUT}/F_clear{side}', (len(A), 4, 17, 2 * C, 2 * C)); np.savez_compressed(f'{OUT}/FM_clear{side}.npz', K=np.stack([a[0] for a in A]), hide=np.stack([a[1] for a in A]), other=np.stack([a[2] for a in A]), t=np.stack([a[3] for a in A]), yx=np.array([a[4] for a in A]), **{k: np.array([a[5][k] for a in A]) for k in ('place', 'line_or_gap')}, win=np.array([a[5]['window'] for a in A]), piece=np.array([f"{a[5]['window']}_{a[5]['y']}_{a[5]['x']}" for a in A]), area=np.array([int(a[5]['area']) for a in A]), tmed=np.array([float(a[5]['t_median']) for a in A]))
    print('side', side, 'listed', len(R), 'patches', len(A), 'pieces', len({(a[5]['window'], a[5]['y'], a[5]['x']) for a in A}), 'places', len({a[5]['place'] for a in A}), 'dropped', D, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
def test():
    g = np.random.default_rng(0); t = np.zeros((1024, 1024), np.uint8); t[300:700, 400:430] = 230; t[300:330, 400:600] = 230; v = g.integers(60, 110, (17, 1024, 1024)).astype(np.uint8); P = np.ones(t.shape, bool); lab, _ = ndi.label(t >= 128); q = np.argwhere(lab == 1); y, x = q[len(q) // 2]
    o, d = pieces(v, t, P, [dict(y=y, x=x, area=int((lab == 1).sum()))], 0, 'A'); r = [('patches made', len(o) >= 2), ('K is the stroke in a 64 box', all(a[1].sum() > 0 and not a[1][:32].any() and not a[1][96:].any() for a in o)), ('bare spots hold no label', all(not a[2][j][sdist(a[1]) <= REACH].any() for a in o for j in (1, 2, 3))), ('crop 0 is the window at its centre', all(np.array_equal(a[0][0], v[:, a[5][0][0] - C:a[5][0][0] + C, a[5][0][1] - C:a[5][0][1] + C]) for a in o))]
    [print('PASS' if b else 'FAIL', a) for a, b in r]; print(len(o), d); sys.exit(0 if all(b for _, b in r) else 1)
if __name__ == '__main__': test() if sys.argv[1] == 'test' else main(sys.argv[1])
