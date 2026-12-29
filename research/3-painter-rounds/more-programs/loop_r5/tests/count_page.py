"""count_page.py SIDE N: how often does a page tile of whole letters fit on bare host papyrus? Labels only (teacher map and papyrus mask of the side's own training kit, memory-mapped); no CT is read, no reader, no score."""
import sys, os, json, time, resource, importlib.util as iu, numpy as np, cv2
cv2.setNumThreads(1); H = 'LABS/loop_r5'; F = 'LABS/first_painters/'; P4 = f'{F}/data/teach/paris4'
def mod(n, p): s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); s.loader.exec_module(m); return m
dv = mod('dv', f'{H}/dv.py'); gen = mod('gen', 'LABS/script0211/code/gen.py'); side, N = sys.argv[1], int(sys.argv[2]); PJ = json.load(open(f'{H}/PEN.json'))[side]; PEN = PJ['pen']
kit, hosts = dict(A=(f'{P4}/kits/kit_P4A', 'LABS/p4mirror/big/HOSTS_P4M.npz'), B=(f'{P4}/kits/kit_P4B', f'{P4}/g2/HOSTS_P4v3.npz'))[side]
J = json.load(open(f'{kit}/STORES.json'))['stores']; T = np.load(f'{kit}/t_0.npy', mmap_mode='r'); PB = np.load(f'{kit}/pap_0.npy', mmap_mode='r'); ws = sorted(set(np.load(hosts)['host'].astype(str))); k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); LAB = []
for w in ws:
    i = J[w][1]; t = np.asarray(T[i]); p = np.unpackbits(PB[i], axis=-1).astype(bool)[:t.shape[0], :t.shape[1]]; bad = cv2.dilate(((t >= 64) | ~p).astype(np.uint8), k8) > 0; l = np.full(t.shape, 255, np.uint8); l[~bad] = 0; l[(t >= 128) & p] = 1; LAB.append(l)
print(side, len(ws), 'host windows, bare share', round(float(np.mean([(l == 0).mean() for l in LAB])), 3), flush=True)
spec = dict(size=960, min_px=400, pitch=PJ['pitch'], height=PJ['height'], pen=PJ['pen']); MIN = 60; r = np.random.default_rng(5); t0 = time.time(); hit = tries = 0; ka = []; sz = []; tp = 0.; nw = set(); own = []
for _ in range(N):
    a = time.time(); ID0 = dv.page_tile(r, gen, spec); tp += time.time() - a
    for _ in range(60):
        tries += 1; q = int(r.integers(len(ws))); l = LAB[q]; y, x = (int(v) for v in r.integers(0, l.shape[0] - 159, 2)); ID, lost = dv.page_fit(ID0, l[y:y + 160, x:x + 160]); c = (slice(16, 144),) * 2; G = [(ID > 0) & (ID % 2 == g) for g in (1, 0)]
        if min(int(g[c].sum()) for g in G) < 2 * MIN or lost[c].sum() > .5 * (ID0[c] > 0).sum(): continue
        hit += 1; nw.add(q); ka += [int(g[c].sum()) for g in G]; sz.append(len(np.unique(ID[c])) - 1); own += [max(np.ptp(np.nonzero(dv.own_comp(g))[0]), np.ptp(np.nonzero(dv.own_comp(g))[1])) for g in G]; break
print(f'{side} pen x {PEN:g}: page tiles placed {hit} of {N}, {tries / max(hit, 1):.1f} tries each; page {tp / N * 1000:.0f} ms; windows used {len(nw)}; ink px a group in the crop, median {np.median(ka):.0f} (10-90 %: {np.percentile(ka, 10):.0f}-{np.percentile(ka, 90):.0f}); letters a crop {np.mean(sz):.1f}; largest piece spans > 88 px in {np.mean(np.array(own) > 88):.2f}; {time.time() - t0:.0f} s; RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
