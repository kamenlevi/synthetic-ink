"""mk_donors.py: the ladder's donor letters, per side, by the filed real-letter rule (4-connected pieces of teacher t >= 128 on papyrus = the training pool's own ink label, >= 120 px, median t < 208 = faint; the filed rule's closing step changes nothing but the 3 px next to a window's border). Side A: P4B windows, side B: P4A windows, EVEN V4FIT places only. -> DONORS_<side>.tsv (window, place, area, one px of the letter)"""
import sys, csv, json, hashlib, numpy as np; from scipy import ndimage as ndi
F = 'LABS/first_painters/'; K = f'{F}/data/teach/paris4/kits'; R = [r for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')]; even = lambda p: int(hashlib.md5((p + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
sys.path.insert(0, f'{F}/code/proxy4'); import a3data as A
for s, kit, half in (('A', 'kit_P4A', 'P4B'), ('B', 'kit_P4B', 'P4A')):
    D = A.Data(f'{K}/{kit}', 0) if any(q['fold'] == 0 for q in json.load(open(f'{K}/{kit}/MANIFEST_V5.json'))['windows']) else A.Data(f'{K}/{kit}', 1); out = []; W = [r for r in R if r['half'] == half and even(r['place'])]; off = 0; miss = [r['win'] for r in W if r['win'] not in D.names]
    for r in W:
        if r['win'] in miss: continue
        t, P = D.T(r['win']), D.P(r['win']); lab, n = ndi.label((t >= 128) & P)
        for c, sl in enumerate(ndi.find_objects(lab), 1):
            k = (lab[sl] == c); m = np.median(t[sl][k]); 
            if k.sum() < 120 or m >= 208: continue
            Y, X = np.nonzero(k); Y, X = Y + sl[0].start, X + sl[1].start; b = (slice(max(Y.min() - 12, 0), Y.max() + 13), slice(max(X.min() - 12, 0), X.max() + 13)); q = np.zeros(t.shape, bool)[b]; q[Y - b[0].start, X - b[1].start] = True
            if (~P[b] & (ndi.distance_transform_edt(~q) < 11)).any(): off += 1; continue          # a hole or the sheet's edge within the patch: the bare patches never have one
            y, x = np.argwhere(k)[0]; out.append((r['win'], r['place'], int(k.sum()), int(sl[0].start + y), int(sl[1].start + x)))
    f = f'DONORS_{s}.tsv'; open(f, 'w').write('window\tplace\tarea\ty\tx\n' + ''.join('\t'.join(map(str, o)) + '\n' for o in sorted(out))); print(s, half, 'even windows', len(W), 'not in the training kit', len(miss), 'left out for a hole or sheet edge within 11 px', off, 'faint letters', len(out), 'on', len({o[1] for o in out}), 'places', hashlib.md5(open(f, 'rb').read()).hexdigest())
