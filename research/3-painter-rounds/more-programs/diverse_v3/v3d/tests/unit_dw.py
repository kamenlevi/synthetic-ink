"""Synthetic checks of the DW trim (no real letter, no build): (0) dw = 0 keeps exactly what b4fe3fc8 keeps, with and without DF; (1) without DW wide blobs are dropped more often, with DW the drop rate is about flat in width; (2) DW still drops the odd shapes; (3) the fragment share is kept under DF + DW; (4) every dial OFF = OFF."""
import sys, os, importlib.util as iu, numpy as np, cv2
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
def load(n, f): sp = iu.spec_from_file_location(n, f); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
old, new = load('dv_old', f'{H}/tests/dv_b4fe3fc8.py'), load('dv_new', f'{H}/dv.py'); r = np.random.default_rng(7); lab, wid, odd, fr = [], [], [], []
for i in range(300):          # ellipses with log-normal widths; 15 % 'odd' (a cross instead of an ellipse); 30 % with a detached fragment
    L = np.zeros((160, 160), np.uint8); w = int(np.clip(np.exp(r.normal(np.log(17), .45)), 7, 50)); h = int(np.clip(r.normal(18, 3), 10, 28)); o = r.random() < .15; f = r.random() < .3
    if o: cv2.line(L, (80 - w, 80 - h), (80 + w, 80 + h), 1, 4); cv2.line(L, (80 - w, 80 + h), (80 + w, 80 - h), 1, 4)
    else: cv2.ellipse(L, (80, 80), (w, h), float(r.normal(0, 4)), 0, 360, 1, -1)
    if f: cv2.circle(L, (80 + w + 8, 80), 3, 1, -1)
    lab.append(L); wid.append(w); odd.append(o); fr.append(f)
lab, wid, odd, fr = np.stack(lab), np.array(wid), np.array(odd), np.array(fr); its = [[np.array([i]) for i in range(300)]]; comp = np.arange(300); res = []; ok = lambda n, c, x='': res.append(bool(c)) or print('PASS' if c else 'FAIL', n, x)
kp = lambda o: np.isin(np.arange(300), np.concatenate(o[0])); K = {}
for fg in (False, True): a, b = kp(old.trim_typical(its, lab, comp, .2, frag=fg)[0]), kp(new.trim_typical(its, lab, comp, .2, frag=fg)[0]); ok(f'0 dw 0 = b4fe3fc8, DF {fg}', (a == b).all()); K[fg] = b
o, inf = new.trim_typical(its, lab, comp, .2, frag=True, dw=20); k = kp(o); q = np.argsort(np.argsort(wid)) // 60; rate = lambda k_: [round(float((~k_)[q == j].mean()), 2) for j in range(5)]
ok('1 drop rate by width fifth', rate(K[True])[4] > .3 and max(rate(k)) - min(rate(k)) < .15, f'without DW {rate(K[True])}, with DW {rate(k)}'); ok('1 widest kept', inf[0]['box_w']['kept'][2] >= .95 * inf[0]['box_w']['all'][2], str(inf[0]['box_w']))
ok('2 odd shapes dropped more', (~k)[odd].mean() > 2 * (~k)[~odd].mean(), f'odd {(~k)[odd].mean():.2f}, plain {(~k)[~odd].mean():.2f}'); ok('3 fragment share kept', abs(fr[k].mean() - fr.mean()) < .02, f'{fr.mean():.3f} -> {fr[k].mean():.3f}'); ok('3 dropped 20 %', abs((~k).mean() - .2) < .02)
ok('4 OFF', new.is_off(dict(new.OFF)) and new.OFF['DW'] == 0); print(sum(res), 'of', len(res), 'PASS')
