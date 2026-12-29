"""rallp_maps.py (lab million; the lead 22 Dec 17:17:38, the judge 17:16:36, lab history 17:19:11): what RALLP_S sees, as a soft answer for OURREADER-M alone. Mean chance of ink of its three starts 511 512 513 on windows of atra9/new139up that it NEVER learned. Processor only.
READER: lab bigjudge's quick.py, Reader 'S', unchanged (tiles of 576 px, window's median and quartile distance, holes filled and left out of the norms).
  same                  control: SCALE128's stored map of one used 0814 window and its stored scale must come out again
  read LIST PART OF     windows of LIST (names, one a line), the PART-th of every OF; goes on where it stopped
  end LIST              after all parts: every map against its label, INFO.json
OUT  DISK/Prizes/MILLION/rallp_maps/map.npy (274, 1024, 1024) uint8, row = row in new139up: 0 to 254 = chance x 254, 255 = NO MAP (weight 0): window not in the list, missing papyrus. INFO.json names the windows read."""
import sys, os; os.environ['OMP_NUM_THREADS'] = '1'; sys.dont_write_bytecode = True
LB = 'LABS/'; sys.path.insert(0, f'{LB}/bigjudge'); import json, time, hashlib, numpy as np, cv2, quick as Q
D, O = 'DISK/Prizes/atra9/new139up', 'DISK/Prizes/MILLION/rallp_maps'; A = 'LABS/first_painters/data/pod_out/c1222-real1s/out/out'
NETS = {f'{A}/T3__RALLP_S__0B__s511.pt': '1a80b0ed1a8e9bca23c4a23d28c238c0', f'{A}/T3__RALLP_S__0B__s512.pt': 'aa1fbce443b7da8c7901d4fd8d3edc44', f'{A}/T3__RALLP_S__0B__s513.pt': '291bc4d41b5d108319a4fb84cd6e5348'}; QUICK = '9025e9ecc45f63PLACE_B2e20664b0a1d3c3'
md5 = Q.md5; Q.md5(Q.__file__) == QUICK or sys.exit('quick.py changed')
def nets(): return [Q.Reader('S', f) if md5(f) == m else sys.exit('other weights') for f, m in NETS.items()]
def scale(v): p = (v > 0).any(0)[::8, ::8]; a, m, b = np.percentile(v[:, ::8, ::8][:, p], [25, 50, 75]); return float(m), float(max(b - a, 1))
def rows(lst):
    """row in new139up of every listed window; refuses what RALLP_S learned"""
    n = [q['name'] for q in json.load(open(f'{D}/names.json'))]; w = open(lst).read().split(); own = {q['name'].split('_', 1)[1] for q in json.load(open('DISK/Prizes/atra9/new213/names.json'))}; bad = [x for x in w if x.split('_', 1)[1] in own]; not bad or sys.exit(f'{len(bad)} listed windows are lessons of RALLP_S: {bad[:3]}'); len(set(w)) == len(w) or sys.exit('a name twice'); return [n.index(x) for x in w], n
def auc(m, i, b): s = np.sort(m[b]); return float((np.searchsorted(s, m[i], 'left') + np.searchsorted(s, m[i], 'right')).mean() / 2 / len(s))
def one(R, v): return np.mean([Q.sig(r.window(v, scale(v)).astype(np.float64)) for r in R], 0)
def same():
    J = json.load(open('DISK/Prizes/scale128_maps/seen576/SEEN576__RALLP_S__s511.json'))['windows']; M = np.load('DISK/Prizes/scale128_maps/seen576/SEEN576__RALLP_S__s511.npy', mmap_mode='r'); w = [q for q in Q.windows() if q['scroll'] == '0814'][7]; v = Q.layers(w); s = scale(v); f, m = next(iter(NETS.items())); assert md5(f) == m; t = time.process_time(); a = Q.Reader('S', f).window(v, w['stats']); b = np.asarray(M[J.index(w['number'])], np.float32); k = np.isfinite(b); g = np.abs(a - b)[k] if np.nanmin(b) < 0 else np.abs(Q.sig(a) - b)[k]
    print(w['win'], 'scale stored', w['stats'], 'mine', s, '| px with an answer in both', int((k & np.isfinite(a)).sum()), 'of', int(k.sum()), f'| stored map from {np.nanmin(b):.2f} to {np.nanmax(b):.2f}; largest gap {np.nanmax(g):.5f}, mean {np.nanmean(g):.6f} | likeness {np.corrcoef(a[k], b[k])[0, 1]:.6f}; {time.process_time() - t:.0f} core s for 4 tiles')
def read(lst, part, of):
    r, n = rows(lst); part, of = int(part), int(of); os.makedirs(O, exist_ok=True); f = f'{O}/map.npy'
    if not os.path.exists(f): part == 0 or sys.exit('part 0 lays the file'); z = np.lib.format.open_memmap(f + '.new', mode='w+', dtype=np.uint8, shape=(len(n), 1024, 1024)); [z.__setitem__(slice(i, i + 16), 255) for i in range(0, len(n), 16)]; z.flush(); del z; os.replace(f + '.new', f)
    z = np.load(f, mmap_mode='r+'); V = np.load(f'{D}/v.npy', mmap_mode='r'); R = nets(); L = f'{O}/done_{part}_{of}.txt'; done = set(open(L).read().split()) if os.path.exists(L) else set(); t0 = time.time()
    for j in r[part::of]:
        if n[j] in done: continue
        v = np.array(V[j]); m = one(R, v); q = np.isfinite(m) & (v > 0).any(0); u = np.full(m.shape, 255, np.uint8); u[q] = np.rint(m[q] * 254).astype(np.uint8); z[j] = u; z.flush(); open(L, 'a').write(n[j] + '\n'); print(f'{time.time() - t0:.0f}s {n[j]} {time.process_time():.0f} core s, ink called over .5: {(m[q] > .5).mean():.1%}', flush=True)
    any(r_.fc.COUNT['conv pytorch'] for r_ in R[:1]) and sys.exit('slow way used'); print('PART DONE', part, of, Q.peak(), flush=True)
def end(lst):
    r, n = rows(lst); z = np.load(f'{O}/map.npy', mmap_mode='r'); B = np.load(f'{D}/b0.npy', mmap_mode='r'); done = set().union(*[set(open(f'{O}/{f}').read().split()) for f in os.listdir(O) if f.startswith('done_')]); T = []
    for j in range(len(n)):
        u = np.asarray(z[j]); ((u != 255).any() == (j in r)) or sys.exit(f'{n[j]}: map where none belongs, or none where one does')
        if j not in r: continue
        y = np.asarray(B[j]); s = cv2.GaussianBlur(np.where(u == 255, 0, u).astype(np.float32), (0, 0), 1.5); i = (y == 1) & (u != 255); d = cv2.distanceTransform((y != 1).astype(np.uint8), cv2.DIST_L2, 5); b = (y == 0) & (u != 255) & (d >= 8); T.append((n[j], auc(s, i, b) if i.sum() > 500 and b.sum() > 500 else None, float((u[u != 255] > 127).mean())))
    done == {n[j] for j in r} or sys.exit('not all windows read'); a = np.array([t[1] for t in T if t[1] is not None]); print(f'{len(T)} windows, {len(a)} with enough ink: a letter px beats a bare one {a.mean():.3f}; 5/25/50/75/95 %', np.percentile(a, [5, 25, 50, 75, 95]).round(3).tolist(), '\nlowest:', sorted((round(t[1], 3), t[0]) for t in T if t[1] is not None)[:12]); json.dump(dict(what='mean chance of ink of RALLP_S 511 512 513 (public real letters only), soft answer for OURREADER-M alone, never OURREADER-F, this Mac only; 255 = no map, weight 0; no map on what it learned', made_by='lab million rallp_maps.py', code=md5(os.path.abspath(__file__)), quick=QUICK, weights=list(NETS.values()), windows=[dict(name=t[0], row=n.index(t[0]), letter_over_bare=t[1], called_ink=t[2]) for t in T], list_md5=md5(lst), v_names_md5=md5(f'{D}/names.json'), md5=dict(map=md5(f'{O}/map.npy'))), open(f'{O}/INFO.json', 'w'), indent=0); print('INFO', md5(f'{O}/INFO.json'), 'map', md5(f'{O}/map.npy'))
if __name__ == '__main__': dict(same=same, read=read, end=end)[sys.argv[1]](*sys.argv[2:])
