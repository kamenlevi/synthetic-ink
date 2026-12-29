"""lab c6 b1_check.py: (274) cd113b9a 3 (b1). The C6 trainer at P* (train3c6.py, run_c6train.sh OUT P* 200: --steps 19200 --stop-after 200 --helpers 2) must build 200 steps without error, and its F log must record the F of every
painted item, letters and neighbours. PASS iff: the steplog has 200 batches and 200 losses, P_FE3 == the filed P* (from the c1 OUT.json, PASS), and, for every batch k < 200 of the F log (c6dial.read, deduped): exactly 2 role-a
and 2 role-b rows (pairs 0 and 1), every row's F == T1R0's F (F_FE3 in the steplog), and >= 1 neighbour row over k < 200 (P* > 0). Neighbour count and per-k counts are reported.
"""
import sys, json, hashlib, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import c6dial
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
lg, fl, c1, out = sys.argv[1:5]; os.path.exists(out) and sys.exit('REFUSED: output exists'); S, C1 = json.load(open(lg)), json.load(open(c1)); C1['PASS'] is True or sys.exit('REFUSED: c1 did not PASS')
R = [r for r in c6dial.read(fl) if r['k'] < 200]; F = S['F_FE3']; by = collections.defaultdict(list)
for r in R: by[r['k']].append(r)
per_k = all(sum(x['role'] == 'a' for x in by[k]) == 2 and sum(x['role'] == 'b' for x in by[k]) == 2 for k in range(200)); allF = all(r['F'] == F for r in R); nn = sum(r['role'] == 'n' for r in R)
O = dict(note='the F log may gain rows after the steplog is written (C.Ahead helpers prefetch past --stop-after); only k < 200 is read', tool='b1_check.py', filed='(274) cd113b9a 3 (b1)', steplog=md5f(lg), flog=md5f(fl), c1=md5f(c1), P_star=C1['P_star'], P_run=S['P_FE3'], F=F, batches=len(S['batches']), losses=len(S['losses']), rows=len(R), letters=sum(r['role'] != 'n' for r in R), neighbours=nn,
         every_k_two_pairs=per_k, all_F_equal_T1R0=allF, PASS=len(S['batches']) == 200 and len(S['losses']) == 200 and S['P_FE3'] == C1['P_star'] and per_k and allF and nn >= 1, flog_md5_at_steplog=S['flog'], code=md5f(os.path.abspath(__file__)))
json.dump(O, open(out, 'w'), indent=1); print('B1', 'PASS' if O['PASS'] else 'FAIL', 'batches', O['batches'], 'losses', O['losses'], 'letters', O['letters'], 'neighbours', nn, 'allF', allF, out, md5f(out))
