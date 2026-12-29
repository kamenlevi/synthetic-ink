"""
Runs train3p4sc.py 2fbb9e4c UNCHANGED as __main__ (runpy) with --stop-after 200 and helpers 0 (draws in this process), with two pass-through recorders and no draw added:
  (1) ink.use, wrapped OUTSIDE the dial (as lab variety variety.py b3888210 lines 215-218): records (item, final shift o[2], f o[3], law entry key) of every use; f is uselaw.draw's fac of the final shift (clip to the law's w['f']);
      the key is main4so.Ink.use's own law key f'{ink.m} {ink.sc[item]}' (ink.m = 1 - the cell's fold, ink.sc[item] = the item's scroll), read from the ink at each use;
  (2) X15.fe2x, wrapped INSIDE the dial (installed before build, so the dial's own F override happens around it): records k_FE3 = X15.F_FE3 x sum_E / KREF_H per painted view, exactly fe3's own k line (MODE FE3).

Measured: f_at_ceiling = share of painted uses whose f is at that use's own entry ceiling L['strength'][key]['f'][1] (1e-9 tolerance; v2 compared every use with the table's largest ceiling 2.45, which '1 ...' entries cannot reach);
by_entry = per key: painted uses, all uses, the entry's f range, the share at its own ceiling and at its own floor. Also f_at_floor (the table's smallest floor, as v2), f's 5 / 50 / 95 %, and k_FE3's 5 / 50 / 95 %.
With no law table on the ink object, every use is compared with the largest f seen, said so (as v2); a painted use whose key is not in the law table REFUSES (nothing written).
"""
import hashlib, json, os, runpy, sys, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
TSC = f'{H}/train3p4sc.py'; md5f(TSC) == '2fbb9e4c70c97639ad7f143dc014dc3b' or sys.exit('REFUSED: train3p4sc is not 2fbb9e4c')
arm, podlog, out = sys.argv[1:4]; sys.argv[4] == '--' or sys.exit('usage'); targs = sys.argv[5:]
'--helpers' not in targs and '--stop-after' in targs and targs[targs.index('--stop-after') + 1] == '200' and f'{arm}:511' in targs and out in targs or sys.exit('REFUSED: need ARM:511, OUT, --stop-after 200, no --helpers')
J0 = json.load(open(podlog)); J0['arm'] == 'SC' + arm and J0['seed'] == 511 or sys.exit('REFUSED: pod log is not this arm / s511')
_a = sys.argv; sys.argv = [TSC]; import train3p4r2 as R2; import dial_bright as DB; sys.argv = _a
import numpy as np
X15 = R2.X15; USES, KS, INK = [], [], {}
_fe2x = X15.fe2x
def fe2x(B, E, m, s_, K):          # inner recorder: the dial calls this with X15.F_FE3 already set to D.F x factor
    if X15.MODE == 'FE3' and np.asarray(m, bool).any() and s_ >= 0: KS.append(float(X15.F_FE3) * float(np.asarray(E, np.float64)[:, np.asarray(m, bool)].sum(0).mean()) / float(X15.KREF_H))
    return _fe2x(B, E, m, s_, K)
X15.fe2x = fe2x
_install = DB.Dial.install
def install(self, z):
    r = _install(self, z); INK['ink'] = self.ink; inner = self.ink.use; ink_ = self.ink
    def use(*a, **k):
        o = inner(*a, **k); USES.append((int(o[0]), None if o[2] is None else int(o[2]), float(o[3]), f'{ink_.m} {ink_.sc[int(o[0])]}')); return o      # key = main4so.Ink.use's law key
    self.ink.use = use; return r          # outer recorder: pass-through, after the dial's own wrapper
DB.Dial.install = install
t0 = time.time(); sys.argv = [TSC] + targs
try: runpy.run_path(TSC, run_name='__main__')
except SystemExit as e: e.code in (None, 0) or sys.exit(f'train3p4sc exited {e.code}')
sys.argv = _a; nm = f'T3__SC{arm}__0B__s511'; lg = f'{out}/{nm}.steplog.json'; J1 = json.load(open(lg))
rel = lambda u, v: abs(u - v) <= 1e-6 * max(abs(u), abs(v), 1e-12)
ok1 = lambda a, b: (a['x_md5'] == b['x_md5'] or rel(a['x_sum'], b['x_sum'])) and (a['y_md5'] == b['y_md5'] or rel(a['y_sum'], b['y_sum'])) and a['x_shape'] == b['x_shape'] and a['y_shape'] == b['y_shape']      # (258) 2's rule, as cmp_batches 1c791bd7
n = min(len(J0['batches']), len(J1['batches'])); same = [ok1(a, b) for a, b in zip(J0['batches'], J1['batches'])]; nsame = int(sum(same)); nmd5 = int(sum(a['x_md5'] == b['x_md5'] and a['y_md5'] == b['y_md5'] for a, b in zip(J0['batches'], J1['batches'])))
n == 200 and nsame == 200 or sys.exit(f'REFUSED: the run is not the pod stream ({nsame} / {n} batches pass (258) 2); nothing written')
ink = INK.get('ink'); law = None
for at in ('L', 'laws', 'LAWS', 'law'):
    v = getattr(ink, at, None)
    if isinstance(v, dict) and 'strength' in v: law = {k_: v['strength'][k_]['f'] for k_ in v['strength']}; break
f = np.array([u[2] for u in USES if u[1] is not None], float); fall = np.array([u[2] for u in USES], float); k = np.array(KS, float); fkey = [u[3] for u in USES if u[1] is not None]
ceil = (max(c[1] for c in law.values()) if law else float(f.max()) if len(f) else float('nan')); floor_ = (min(c[0] for c in law.values()) if law else 0.2)
not law or all(c in law for c in fkey) or sys.exit(f'REFUSED: painted use keys not in the law table: {sorted(set(fkey) - set(law))}; nothing written')
cown = np.array([law[c][1] if law else ceil for c in fkey], float); fown = np.array([law[c][0] if law else 0.2 for c in fkey], float)      # each painted use's own entry ceiling / floor
atc, atf = f >= cown - 1e-9, f <= fown + 1e-9; fk = np.array(fkey, object)
by_entry = {c: dict(painted_uses=int((fk == c).sum()), uses=int(sum(u[3] == c for u in USES)), f_range=law[c] if law else None, ceiling=float(cown[fk == c][0]), floor=float(fown[fk == c][0]), at_ceiling=float(atc[fk == c].mean()), at_floor=float(atf[fk == c].mean())) for c in sorted(set(fkey))}
q = lambda v: [float(x) for x in np.percentile(v, [5, 50, 95])] if len(v) else None
R = dict(arm=arm, seed=511, batches_compared=n, batches_pass_258_2=nsame, batches_md5_equal=nmd5, note="f_at_ceiling compares each painted use's f with its own law entry's ceiling (the checker's fix to v2's table-max ceiling); the dial scales F per item in fe2x, not the law f; the arms' k_FE3 is reported alongside", pod_steplog=md5f(podlog), run_steplog=md5f(lg), uses=len(USES), painted_uses=int(len(f)), unpainted_uses=int(len(USES) - len(f)),
         law_f_range=law, ceiling=ceil, ceiling_from=("f_at_ceiling: each use's own entry ceiling law_f_range[key][1]; 'ceiling' is the table's largest, for reference only" if law else 'largest f seen (no law table on the ink object)'), f_at_ceiling=float(np.mean(atc)) if len(f) else None, f_at_floor=float(np.mean(f <= floor_ + 1e-9)) if len(f) else None,
         by_entry=by_entry, f_q05_50_95=q(f), kfe3_views=int(len(k)), kfe3_q05_50_95=q(k), code=md5f(os.path.abspath(__file__)), train3p4sc='2fbb9e4c70c97639ad7f143dc014dc3b', sec=round(time.time() - t0))
json.dump(R, open(f'{out}/STRENGTH_{arm}_511.json', 'w'), indent=1)
print(f'STRENGTH {arm} s511: batches pass (258) 2 {nsame} / {n} ({nmd5} md5-equal); painted uses {len(f)} of {len(USES)}; share at own entry ceiling {R["f_at_ceiling"]} ({R["ceiling_from"]}); at floor {R["f_at_floor"]}; f 5/50/95 {R["f_q05_50_95"]}; k_FE3 5/50/95 {R["kfe3_q05_50_95"]} over {len(k)} views', flush=True)
for c, b in by_entry.items(): print(f'ENTRY {arm} {c}: f range {b["f_range"]}; painted uses {b["painted_uses"]} (all uses {b["uses"]}); at own ceiling {b["ceiling"]} {b["at_ceiling"]}; at own floor {b["floor"]} {b["at_floor"]}', flush=True)
print('OUT', f'{out}/STRENGTH_{arm}_511.json', md5f(f'{out}/STRENGTH_{arm}_511.json'), flush=True)
