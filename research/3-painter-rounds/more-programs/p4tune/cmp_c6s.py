"""lab p4tune: compares two c6s.py outputs of the same cell / arm / seed / K. (268) 1 IDENTITY: every batch k, every slot, x and y md5 equal (REF vs FLAT). (268) 2 for C6S vs REF (T1R0 = PUBF-C on the same hosts):
k-strength quartiles (sE; k = F x sE / KREF_H, same F) within 5 % each; partner fit = ink.use calls per accepted pair, C6S vs REF; G5, paint share, G6 (BASICS real; q_frag beside), G8 (ratio form, (265) B: arm / REF), crop audits.
"""
import sys, json, os, hashlib
r, o, out = sys.argv[1:4]; os.path.exists(out) and sys.exit('REFUSED: output exists'); md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
R, O = json.load(open(r)), json.load(open(o)); all(R[k] == O[k] for k in ('cell', 'arm', 'seed', 'k')) and R['variant'] == 'ref' or sys.exit('REFUSED: not comparable')
bad = [dict(k=k, slots=[j for j in range(len(a)) if a[j] != b[j]]) for k, (a, b) in enumerate(zip(R['slot_md5'], O['slot_md5'])) if a != b]
real_equal = all(a[:12] == b[:12] for a, b in zip(R['slot_md5'], O['slot_md5']))
qr = [b / a - 1 for a, b in zip(R['k_strength']['q'], O['k_strength']['q'])]
C = dict(ref=dict(file=r, md5=md5f(r)), other=dict(file=o, md5=md5f(o), variant=O['variant']), identity=dict(PASS=not bad and len(R['slot_md5']) == len(O['slot_md5']) == R['k'], batches=R['k'], differing=len(bad), first=bad[:10]),
         real_slots_0_11_equal=real_equal, k_quartiles=dict(ref=R['k_strength']['q'], other=O['k_strength']['q'], rel=qr, tol=0.05, PASS=all(abs(x) <= 0.05 for x in qr)),
         partner=dict(ref=R['partner'], other=O['partner'], ratio=O['partner']['calls_per_pair'] / R['partner']['calls_per_pair']),
         G5=dict(ref=R['summary']['G5'], other=O['summary']['G5']), outline=dict(ref=R['summary']['outline'], other=O['summary']['outline']), paint_share=dict(ref=R['paint_share']['share'], other=O['paint_share']['share']),
         G6_basics_real=dict(ref=R['G6_basics_real']['v'], other=O['G6_basics_real']['v']), G6_qfrag=dict(ref=R['G6_qfrag'], other=O['G6_qfrag']),
         G8=dict(ref=R['summary']['G8'], other=O['summary']['G8'], ratio=O['summary']['G8'] / R['summary']['G8'], ratio_tol=0.05, ratio_PASS=abs(O['summary']['G8'] / R['summary']['G8'] - 1) <= 0.05),
         crop_audit=dict(ref=R['crop_audit'], other=O['crop_audit']), code={'cmp_c6s.py': md5f(os.path.abspath(__file__))})
json.dump(C, open(out, 'w'), indent=1); print('CMP', O['variant'], 'identity', C['identity']['PASS'], 'real0-11', real_equal, 'kq', [round(x, 3) for x in qr], C['k_quartiles']['PASS'], 'calls ratio', round(C['partner']['ratio'], 3), 'G5', round(C['G5']['ref'], 1), '->', round(C['G5']['other'], 1),
      'G8 ratio', round(C['G8']['ratio'], 3), 'G6 real', round(C['G6_basics_real']['ref'], 3), '->', round(C['G6_basics_real']['other'], 3), 'crop', O['crop_audit']['PASS'], out, md5f(out))
