"""cmp_batches_nl = cmp_batches 1c791bd7 with the step-1 loss OPTIONAL (lab diverse stream logs are batches only, no losses); the batch rule is unchanged. (258) 16dd191e 2 BATCH RULE on two step logs (the painter lab). For each pair A B: the first N (200) logged batches match if x and y md5 are equal, or, where an md5 differs, x_sum and y_sum agree within 1e-6 relative with equal shapes (ctl_check.batches, imported: ctl_check.py 04631360 unchanged).
Prints MATCH / DIFFER per pair, with the md5-equal count, worst relative sum difference, and beside: step-1 losses and their relative gap, arm / seed / steps / F_FE3 / device of each log. Writes OUT.json (refuses to overwrite).
"""
import argparse, json, os, sys, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
md5f(f'{H}/ctl_check.py') == '04631360aa62b08b796decf406040ab9' or sys.exit('REFUSED: ctl_check.py is not 04631360')
import ctl_check as K
p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('logs', nargs='+'); p.add_argument('--n', type=int, default=200); a = p.parse_args()
len(a.logs) % 2 == 0 or sys.exit('REFUSED: logs come in pairs'); os.path.exists(a.out) and sys.exit('REFUSED: OUT exists')
V = []
for A_, B_ in zip(a.logs[::2], a.logs[1::2]):
    LA, LB = json.load(open(A_)), json.load(open(B_)); ok, eq, worst = K.batches(LA, LB, a.n); L1 = lambda L: (L.get('losses') or [float('nan')])[0]; l1 = K.rel(L1(LA), L1(LB)) if LA.get('losses') and LB.get('losses') else float('nan')
    who = lambda L: dict(arm=L.get('arm'), seed=L.get('seed'), steps=L.get('steps'), F_FE3=L.get('F_FE3'), device=L.get('device'), gpu=L.get('gpu'), n_batches=len(L['batches']))
    V.append(dict(a=A_, a_md5=md5f(A_), b=B_, b_md5=md5f(B_), match=bool(ok), batches_md5_equal=eq, n=a.n, worst_rel_sum=worst, loss1=[L1(LA), L1(LB)], loss1_rel=l1, a_run=who(LA), b_run=who(LB)))
    print('MATCH' if ok else 'DIFFER', f'| {eq} / {a.n} md5-equal, worst rel {worst:.2e} | step-1 loss {L1(LA):.7f} vs {L1(LB):.7f} (rel {l1:.1e}) | A {who(LA)} | B {who(LB)}', flush=True)
json.dump(dict(rule='(258) 16dd191e 2 batch rule via ctl_check 04631360', code=md5f(os.path.abspath(__file__)), pairs=V), open(a.out, 'w'), indent=1); print('OUT', a.out, md5f(a.out))
