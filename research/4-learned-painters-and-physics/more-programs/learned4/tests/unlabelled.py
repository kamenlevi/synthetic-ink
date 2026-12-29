"""lab learned4 unlabelled.py [write]: do the bare twins of my folders come from papyrus the 1.129 um label scan never saw (lab real3 15:51:11)? There '0' says 'nobody looked', not 'bare'. Per laid stroke: the bare spot's px under the stroke's outline + 6 px against LABELSCAN_0139.npz, 2 cells of 16 px taken off at its edge. A stroke is 'seen' only if every such px lies inside. write: rows of all pairs with an unseen twin, joined with the DROP.npy that is there -> out/DROP_<folder>_seen.npy (nothing in the folder is touched)."""
import sys, json, numpy as np; from scipy import ndimage as ndi; H = 'LABS/'; L4 = H + '/learned4'; Z = np.load(H + '/real3b/LABELSCAN_0139.npz'); K = set(Z.files); A = np.load(H + '/ink139/big/META.npz')
nm = {q['name'].split('_', 1)[1]: f'new213_{i}' for i, q in enumerate(json.load(open('DISK/Prizes/atra9/new213/names.json')))}; pk = {v: f"pack1_{k.split(':')[1]}" for k, v in json.load(open('DISK/Prizes/freegpu/pack1_KEY.json'))['names'].items() if k.startswith('0:')}          # row order as in lab real3's out_pack1.py
def scan(win):
    k = nm.get(win.split('0139_', 1)[1]) if win.startswith('r9_') else pk.get(win)
    if k is None or k not in K: return None
    m = np.unpackbits(Z[k], axis=-1).astype(bool)[:64, :64]; RAW[win] = np.kron(m, np.ones((16, 16), bool)); m = ndi.binary_erosion(np.pad(m, 1, 'edge'), np.ones((3, 3)), iterations=2, border_value=1)[1:-1, 1:-1]; return np.kron(m, np.ones((16, 16), bool))
C, RAW = {}, {}
for F, set_ in (('LEARNED4_moved0139b', 'N139'), ('LEARNED4_moved0139', 'P139')):
    D = 'DISK/Prizes/READERWORK11/' + F; L = np.load(D + '/letters.npy'); B = np.load(f'DISK/LAB_LEARNED4/{set_}/META.npz'); n0 = len(A['win']); none, let, twin, frame = {}, [], [], []
    for p, _, i, j, *_ in L.tolist():
        Q, r, at = (A, i, 4 + j) if i < n0 else (B, i - n0, 1 + j); w = str(Q['win'][r]); m = C.setdefault(w, scan(w))
        if m is None: none[w] = none.get(w, 0) + 1; twin.append(np.nan); let.append(np.nan); continue
        s = Q['sd'][r] <= 6; v = []
        for y, x in (Q['yx'][r][0], Q['yx'][r][at]): b = np.pad(m, 64, constant_values=False)[int(y):int(y) + 128, int(x):int(x) + 128]; v.append(b[s].mean())
        let.append(v[0]); twin.append(v[1]); y, x = Q['yx'][r][0]; core = Q['sd'][r] <= 0; frame.append((np.pad(RAW[w], 64)[int(y):int(y) + 128, int(x):int(x) + 128][core].mean(), RAW[w].mean()))
    fr = np.array(frame); cutw = fr[:, 1] < .98; print(f'   frame check, no margin: ink of the letters inside {fr[:, 0].mean():.4f}; in windows only partly covered ({int(cutw.sum())} strokes, covered on average {fr[cutw, 1].mean():.2f}): {fr[cutw, 0].mean():.4f}')
    let, twin = np.array(let), np.array(twin); known = np.isfinite(twin); un = known & (twin < 1); print(f'{F}: {len(L)} laid strokes | window not in the table: {int((~known).sum())} strokes, {len(none)} windows {list(none)[:4]} | twin wholly inside the label scan {int((known & (twin == 1)).sum())}, partly {int((known & (twin < 1) & (twin > 0)).sum())}, wholly outside {int((twin == 0).sum())} | the LETTERS themselves inside {np.nanmean(let == 1):.3f}'); bad = np.unique(L[un | ~known, 0]); dr = np.unique(np.load(D + '/DROP.npy') // 2); al = np.unique(np.concatenate([bad, dr])); print(f'   pairs with an unseen or unknown twin {len(bad)} of 750 ({len(bad) / 750:.1%}); with the {len(dr)} dropped before: {len(al)} go, {750 - len(al)} stay'); k = ~np.isin(L[:, 0], al); print('   left: strokes', int(k.sum()), 'different cuts', len(np.unique(L[k, 2])))
    if sys.argv[1:] == ['write']: np.save(f'{L4}/out/DROP_{F}_seen.npy', np.sort(np.concatenate([2 * al, 2 * al + 1])).astype(np.int64))
