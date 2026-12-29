"""loop/ft/mk_ft3.py: ft3.py = ft2.py 64b7c066 with three changes for round 5 (the judge 21 Dec 23:47: both halves, starts 511 to 514), nothing else:
(1) NEW=<name>:<painter dir>:<dials json> works on BOTH sides. The dials file's own 'side' decides the half (A trains on half P4B's papyrus and is scored on P4A; B the other way round). Side A still goes through lab fasteval's probe.build unchanged; side B uses the same lines with side B's own inputs, which probe.build already uses for DVB4.
(2) a fourth starting reader, 514 (T3__MB__0B__s514, made in the same job as 513), pinned by md5.
(3) 'same STREAM NEW=... SEED N': N batches of a filed stream against the same painter sent down the new path, crop by crop; no training, no letter."""
import hashlib
s = open('ft2.py').read(); assert hashlib.md5(s.encode()).hexdigest() == '64b7c066b5PLACE_A721db87920fc3486c38'
def r(a, b):
    global s; assert s.count(a) == 1, (a[:70], s.count(a)); s = s.replace(a, b)
r('"""loop/ft/ft2.py (made by mk_ft2.py from ft.py 17103aef; the changes are listed there): ', '"""loop/ft/ft3.py (made by mk_ft3.py from ft2.py 64b7c066; the three changes are listed there): ')
r("SRC = {'PUB_A': 'U4R0', 'PUB_B': 'FU5'}\n", """SRC = {'PUB_A': 'U4R0', 'PUB_B': 'FU5'}
Q.PUB = {**Q.PUB, 514: ('mix-0b-b', '9f_MD5_514')}
def side_of(stream): d = json.load(open(stream[4:].split(':')[2])).get('side'); return d if d in ('A', 'B') else Q.stop('dials side')
def build_b(stream, seed, px, a2, R2):
    \"\"\"probe.build's NEW= lines with side B's inputs (those it uses for DVB4)\"\"\"
    import argparse, importlib.util; F, P4D = Q.F, Q.P4D; side = 'P4B'
    a = argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', out='', todo='', items=f'{P4D}/items', r10=None, steps=19200, device='cpu', helpers=0, dry=False, kit=f'{P4D}/kits/kit_{side}', hosts=f'{P4D}/g2/HOSTS_P4v3.npz', cfile=f'{P4D}/podkit_g2b/g2/C_PUBF.json')
    sp = json.load(open(a.split)); R2.F0.m0_check(); R2.CELL = side; g = (a, px, a2, '0B', seed, sp); _, d, dl = stream[4:].split(':'); z, Fe, info = R2.build(*g, 'U4R0'); Fe == 1.36 and R2.CELL == side or Q.stop('F or half')
    q = importlib.util.spec_from_file_location('dv_new', f'{d}/dv.py'); m = importlib.util.module_from_spec(q); q.loader.exec_module(m); D = json.load(open(dl)); D['side'] == 'B' or Q.stop('dials side'); m.install(z.paint, z.paint.ink_, px, R2.X15, dict(m.OFF, **D['dials'])); return z
""".replace('9f_MD5_514', hashlib.md5(open('LABS/first_painters/data/pod_out/mix-0b-b/out/T3__MB__0B__s514.pt', 'rb').read()).hexdigest()))
r("    return Q.build(SRC.get(stream, stream), seed, px, a2, R2)\n", "    if stream.startswith('NEW=') and side_of(stream) == 'B': return build_b(stream, seed, px, a2, R2)\n    return Q.build(SRC.get(stream, stream), seed, px, a2, R2)\n")
r("def logs_of(arms, bseed):", """def same(stream, new, bseed, n):
    \"\"\"the control of change (1): the same painter down both paths gives the same batches\"\"\"
    bseed, n = int(bseed), int(n); R2, px, a2, torch = Q.frozen(); Q.pins(); h = []
    for st in (stream, new): z = build(st, bseed, px, a2, R2); h.append([(Q.md5b(x), Q.md5b(y)) for x, y in (z.at(k) for k in range(n))]); del z
    
def logs_of(arms, bseed):""")
r("dict(train=lambda: train(*a), count=lambda: count(*a), score=lambda: score(*a))", "dict(train=lambda: train(*a), count=lambda: count(*a), score=lambda: score(*a), same=lambda: same(*a))")
open('ft3.py', 'w').write(s); print('ft3.py', hashlib.md5(s.encode()).hexdigest())
