"""lab fine scroll.py: the clear2 measurement on 0139 / 0814 (the judge 2026-12-21 23:10:12 and 23:18:18: the 47 clear stock windows, list 4572a27d, pixels only, no reader, no training; runs only with EXT_2_PASS_47.txt on file).
Only windows with full labels and no masked strip are used. list -> CLEAR_LIST_S.tsv (teacher map only) | prep | go. Place = the window's leak component. Up to 3 patches a piece (few windows). The 'today' arm means nothing here (no surface on file) and is not read."""
import sys; sys.path.insert(0, 'LABS/fine/code'); import clear2 as Z; from clear2 import *
PK = 'LABS/first_painters/data/cgen5/pack'; LST = 'LABS/checks/work/ext2b/LIST_764.tsv'; LF = f'{ROOT}/CLEAR_LIST_S.tsv'
def windows():
    os.path.exists(f'{ROOT}/EXT_2_PASS_47.txt') or stop('no the checker pass on file');     hashlib.md5(open(LST, 'rb').read()).hexdigest() == '4572a27d169c8fc6e17faac970e8bbd0' or stop('the judge list md5'); W = {w['win']: w for w in json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']}; st = json.load(open(f'{PK}/STORES.json'))['stores']; L = [r for r in csv.DictReader(open(LST), delimiter='\t')]; len(L) == 47 or stop('not 47'); all(r['scroll'] in ('PHerc0139', 'PHerc0814') for r in L) or stop('scroll'); return [(r['window'], r['scroll'], W[r['window']], st[r['window']]) for r in sorted(L, key=lambda r: r['window']) if W[r['window']]['labels'] == 'full' and not W[r['window']]['mask']]
def tp(s): t = rows(f'{PK}/t_{s[0]}.npy')(s[1]); return t, np.unpackbits(rows(f'{PK}/pap_{s[0]}.npy')(s[1]), axis=-1).astype(bool)[:, :t.shape[1]]
def mk():
    o = []
    for w, sc, m, s in windows():
        t, Pp = tp(s); lab, n = ndi.label((t >= 128) & Pp); ar = np.bincount(lab.ravel(), minlength=n + 1); ids = [c for c in np.flatnonzero(ar >= 120) if c]
        for c, md in zip(ids, ndi.median(t, lab, ids) if ids else []):
            if md >= 208: q = np.argwhere(lab == c); y, x = q[len(q) // 2]; o.append((w, sc, m['comp'], int(ar[c]), int(y), int(x), int(md)))
    open(LF, 'w').write('window\tscroll\tplace\tarea\ty\tx\tt_median\n' + ''.join('\t'.join(map(str, r)) + '\n' for r in o)); print('windows', len(windows()), 'clear pieces', len(o), {s: sum(r[1] == s for r in o) for s in ('PHerc0139', 'PHerc0814')}, 'places', {s: len({r[2] for r in o if r[1] == s}) for s in ('PHerc0139', 'PHerc0814')}, hashlib.md5(open(LF, 'rb').read()).hexdigest())
def prep(md5):
    hashlib.md5(open(LF, 'rb').read()).hexdigest() == md5 or stop('list changed'); R = list(csv.DictReader(open(LF), delimiter='\t')); raw = open(f'{OUT}/F_clearS.bin', 'wb'); A = []; D = {}
    for wi, (w, sc, m, s) in enumerate(windows()):
        v = rows(f'{PK}/sv_{s[0]}.npy')(s[1]); t, Pp = tp(s); lab, _ = ndi.label((t >= 128) & Pp); vz = (v == 0).mean(0); free = ~(t >= 64) & Pp & (vz < .5)
        for r in (r for r in R if r['window'] == w):
            for rep in range(1 + (int(r['area']) > 4000) + (int(r['area']) > 12000)):
                o = one(v, t, Pp, lab, vz, free, r, np.random.default_rng([891500, wi, int(r['area']), rep]))
                if isinstance(o, str): D[o] = D.get(o, 0) + 1
                else: raw.write(o.pop('X').tobytes()); A.append((o, r))
    raw.close(); pack(f'{OUT}/F_clearS', (len(A), 4, 17, 2 * C, 2 * C)); np.savez_compressed(f'{OUT}/FM_clearS.npz', **{k: np.stack([a[0][k] for a in A]) for k in ('sd', 'bad', 't')}, yx=np.array([a[0]['yx'] for a in A]), **{k: np.array([a[1][q] for a in A]) for k, q in (('win', 'window'), ('place', 'place'), ('scroll', 'scroll'))}, tmed=np.array([float(a[1]['t_median']) for a in A])); print('patches', len(A), {s: sum(a[1]['scroll'] == s for a in A) for s in ('PHerc0139', 'PHerc0814')}, 'dropped', D, 'peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2))
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'list': mk()
    elif a[0] == 'prep': prep(a[1])
    else:
        M = dict(np.load(f'{OUT}/FM_clearS.npz')); A = np.load(f'{OUT}/F_clearS.npy', mmap_mode='r'); box = cen(BOX); R = {}
        for i in range(len(A)):
            q = np.where(box, M['sd'][i], 999.)
            for k, z in measure(np.array(A[i]), q <= 0, q, M['bad'][i]).items(): R.setdefault(k, []).append(z)
        np.savez(f'{ROOT}/out/C_S_0.npz', idx=np.arange(len(A)), place=M['place'], **{k: np.stack(v) for k, v in R.items()}); print('S', len(A), 'patches measured')
