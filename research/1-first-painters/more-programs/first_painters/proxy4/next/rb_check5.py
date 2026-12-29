"""

"""
import os, sys, json, time, glob
DONE = 'TOOLS/rp_jobs/done'; REG = 'DATA/research/gp_pilot/regrow/DESIGN_1128/AHX/ideas_1203/O71/runs/pods.tsv'
CAP = float(sys.argv[2]) if len(sys.argv) > 2 else 3.70; HOLDER = '9odanyw8tusnd3'; HRATE = 0.06; ts = lambda s: time.mktime(time.strptime(s, '%Y-%m-%d %H:%M:%S')); T0 = ts('2026-12-19 10:50:00')
rg = {}
for ln in open(REG):
    f = ln.rstrip('\n').split('\t')
    if len(f) >= 4: rg[f[0]] = (float(f[2]), float(f[3]))
now = time.time(); A = B = 0.0
import re; BL = [l for l in open('TOOLS/prizes/BOARD') if l[20:].startswith('[IDEA-O71 rp_dispatch]') and re.search(r'balance \$([0-9.]+)', l)]; mb = re.search(r'balance \$([0-9.]+)', BL[-1]); tb = ts(BL[-1][:19]); TU = [(ts(l[:19]), float(m_.group(1))) for l in open('TOOLS/prizes/BOARD') if l[20:].startswith('[the lead rb_guard]') and 'TOP-UP seen' in l for m_ in [re.search(r'route B base now ([0-9]+\.[0-9]+)', l)] if m_]; BASE = ([b_ for t_, b_ in TU if t_ <= tb] or [8.64])[-1]; ACC = HRATE * (now - tb) / 3600
for rp in sorted(glob.glob(os.path.join(DONE, '*-0a-50[1-4]*', 'record.json'))):
    job = rp.split('/')[-2]
    if not (job.startswith('rq-0a-') or job.startswith('xq3-0a-')): continue
    for r in json.load(open(rp))['runs']:
        pid = r.get('pod_id')
        if not pid or not r.get('t_create') or ts(r['t_create']) < T0: continue
        if r.get('t_deleted') or r.get('usd') is not None: A += float(r.get('usd') or 0); continue
        rate = float(r.get('usd_per_h') or 0.90); mx, st = rg.get(pid, (None, ts(r['t_create']))); el = (now - st) / 60; A += rate * el / 60; ACC += rate * min(el * 60, max(0.0, now - tb)) / 3600; B += rate * max(0.0, (mx if mx else 37) - el) / 60
hm, hs = rg.get(HOLDER, (150, T0)); hel = (now - hs) / 60; A += HRATE * hel / 60; B += HRATE * max(0.0, hm - hel) / 60
AR = A; ABAL = BASE - float(mb.group(1)) + ACC; A = max(AR, ABAL); print(f'A records {AR:.3f} | A balance {ABAL:.3f} (base {BASE} - posted {mb.group(1)} at {BL[-1][11:19]} + accrual {ACC:.3f})')
w = float(sys.argv[1]); t = A + B + w; print(f"{'OK' if t <= CAP else 'NO'} launch check {time.strftime('%T')}: A {A:.3f} + live worst {B:.3f} + this {w:.3f} = {t:.3f} vs {CAP}"); sys.exit(0 if t <= CAP else 1)
