"""sample_pages.py SIDE N OUT: N page tiles of r5page with their host spots, EVEN places only, for lab match's look check on the wide outlines. Generator seed 5, no pair key, so never a training draw. Labels only (teacher map and papyrus mask of the side's own training kit, memory-mapped); no CT is read, no reader, no score."""
import sys, os, json, time, resource, importlib.util as iu, numpy as np, cv2
cv2.setNumThreads(1); H = 'LABS/loop_r5'; F = 'LABS/first_painters/'; P4 = f'{F}/data/teach/paris4'
def mod(n, p): s = iu.spec_from_file_location(n, p); m = iu.module_from_spec(s); s.loader.exec_module(m); return m
dv = mod('dv', f'{H}/dv.py'); gen = mod('gen', 'LABS/script0211/code/gen.py'); side, N = sys.argv[1], int(sys.argv[2]); PJ = json.load(open(f'{H}/PEN.json'))[side]; PEN = PJ['pen']
kit, hosts = dict(A=(f'{P4}/kits/kit_P4A', 'LABS/p4mirror/big/HOSTS_P4M.npz'), B=(f'{P4}/kits/kit_P4B', f'{P4}/g2/HOSTS_P4v3.npz'))[side]
import csv; PL = {q['win']: q['place'] for q in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}; J = json.load(open(f'{kit}/STORES.json'))['stores']; T = np.load(f'{kit}/t_0.npy', mmap_mode='r'); PB = np.load(f'{kit}/pap_0.npy', mmap_mode='r'); ws = sorted(set(np.load(hosts)['host'].astype(str))); k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)); LAB = []
for w in ws:
    i = J[w][1]; t = np.asarray(T[i]); p = np.unpackbits(PB[i], axis=-1).astype(bool)[:t.shape[0], :t.shape[1]]; bad = cv2.dilate(((t >= 64) | ~p).astype(np.uint8), k8) > 0; l = np.full(t.shape, 255, np.uint8); l[~bad] = 0; l[(t >= 128) & p] = 1; LAB.append(l)
print(side, len(ws), 'host windows, bare share', round(float(np.mean([(l == 0).mean() for l in LAB])), 3), flush=True)
spec = dict(size=960, min_px=400, pitch=PJ['pitch'], height=PJ['height'], pen=PJ['pen']); MIN = 60; r = np.random.default_rng(5); t0 = time.time(); hit = tries = 0; O = dict(ID=[], win=[], tyx=[]); import hashlib; EV = [i for i, w in enumerate(ws) if str(w) in PL and int(hashlib.md5((PL[str(w)] + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0]; ka = []; sz = []; tp = 0.; nw = set(); own = []
c = (slice(16, 144),) * 2; print(side, len(EV), 'even windows', flush=True)
while len(O['ID']) < N:
    ID0 = dv.page_tile(r, gen, spec)
    for _ in range(60):
        q = EV[int(r.integers(len(EV)))]; y, x = (int(v) for v in r.integers(0, LAB[q].shape[0] - 159, 2)); ID, lost = dv.page_fit(ID0, LAB[q][y:y + 160, x:x + 160])
        if lost.any(): continue
        O['ID'].append(ID.astype(np.int32)); O['win'].append(ws[q]); O['tyx'].append((y, x)); break
np.savez_compressed(sys.argv[3], **{k: np.array(v) for k, v in O.items()}); print(side, len(O['ID']), 'tiles on', len(set(O['win'])), 'even windows ->', sys.argv[3], hashlib.md5(open(sys.argv[3], 'rb').read()).hexdigest())
