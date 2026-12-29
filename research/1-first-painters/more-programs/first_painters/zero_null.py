"""Report-only zero-distance null through the gen path: each sampled bank component is re-planted IN PLACE in its own source window (the warp's
1-px border offset compensated; allow = the window's teacher-blank papyrus (as obs; all target stats), min_allow 0 so the in-place halo is accepted; rot 0; a = 1: amp_scale_by dropped, same-window spread ratio = 1), single weighting. Reports the rms and the
share of changed voxels (layers 6..21) on the component's halo (W > 0) between the planted output and the original volume.
"""
import sys, os, json, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location('gnull', sys.argv[1]); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
ROOT = sys.argv[2]; G_NPS = g.nps
for cp in sys.argv[3:]:
    cfg = g.public_variant(json.load(open(cp))); cfg.pop('amp_scale_by', None); cfg['rot_deg_sd'] = 0.0; cfg['amp_match'] = 'none'; sig = json.load(open(cfg['sig']))
    bk = g.Bank(cfg['bank']); items = bk.items[::int(os.environ.get("NULL_STEP", "60"))]; rms, chg, n0 = [], [], 0
    for it in items:
        d = f"{ROOT}/{it['win']}"; sv = np.load(d + '/sv.npy'); t = np.load(d + '/truth.npy'); pap = np.load(d + '/pap.npy').astype(bool)
        from scipy import ndimage as ndi
        blank = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap
        with np.load(f"{bk.dir}/{it['name']}.npz") as z: y0, x0 = int(z['y0']), int(z['x0']); W = z['weight'].astype(np.float32)
        b1 = g.Bank(cfg['bank']); b1.items = [it]; b1.by = {s: ([0] if s == it['strength'] else []) for s in g.SI}
        g.positions = lambda H, W_, h, w, c, r, s: iter([(y0 - 1, x0 - 1)])
        o, tr, uu, mm = g.plant(sv, blank, b1, dict(cfg, strength_mix={it['strength']: 1.0}, min_allow=0.0), np.random.default_rng(1), sig, n=1)
        if not uu: n0 += 1; continue
        hl = W > 0; dd = (o[6:22, y0:y0 + W.shape[0], x0:x0 + W.shape[1]].astype(np.float32) - sv[6:22, y0:y0 + W.shape[0], x0:x0 + W.shape[1]])[:, hl]
        rms.append(float(np.sqrt((dd ** 2).mean()))); chg.append(float((dd != 0).mean()))
    print(os.path.basename(cp), 'n', len(rms), 'not placed', n0, 'halo rms mean %.3f max %.3f | changed share mean %.4f max %.4f' % (np.mean(rms), np.max(rms), np.mean(chg), np.max(chg)), flush=True)
