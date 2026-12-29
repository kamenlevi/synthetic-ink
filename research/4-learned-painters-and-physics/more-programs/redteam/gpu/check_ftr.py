"""check_ftr.py DIR K START...: after a training of ftr.py, before any letter. Hard stops: an arm missing; BASE / TWIN / NONE not on the same batches; two arms with the same body; the fixed 3D first part moved; more differing batches than ft2.py allows. Reported only: is BASE the painter lab's own DVA4 (first/out: same batches, same weights)? No letter, no score."""
import sys, os, json, torch
FO = 'LABS/first_painters/loop/ft/first/out'; A = ('BASE', 'TWIN', 'NONE', 'PUB'); L = lambda f: torch.load(f, map_location='cpu')
def same(a, b): return max(float((a[k].double() - b[k].double()).abs().max()) for k in a)
def one(d, K, s, stem=None):
    J = {a: json.load(open(f'{d}/DVA4.{a}_p{s}_b{s}.json')) for a in A}; W = {a: L(f'{d}/DVA4.{a}_p{s}_b{s}.pt') for a in A}; bad = []
    if any(j['K'] != K for j in J.values()): bad.append('another number of steps')
    if len({J[a]['batches'] for a in A[:3]}) != 1 or J['PUB']['batches'] == J['BASE']['batches']: bad.append('batches')
    if any(J[a]['match'][2] > J[a]['limit'] for a in A): bad.append('pod log')
    B = {a: {k: v for k, v in W[a].items() if k.startswith('body')} for a in A}; S = {a: {k: v for k, v in W[a].items() if k.startswith('stem')} for a in A}
    if not B['BASE'] or not S['BASE'] or any(same(B[a], B[b]) == 0 for i, a in enumerate(A) for b in A[:i]): bad.append('two equal bodies, or no body / stem in the file')
    ref = stem(s) if stem else S['BASE']
    if any(same(S[a], {k: ref[k] for k in S[a]}) > 0 for a in A): bad.append('the first part moved')
    f = f'{FO}/DVA4_p{s}_b{s}'; note = ''
    if K == 1000 and stem and os.path.exists(f + '.json'): q = json.load(open(f + '.json')); note = f"| against PAINTERS's DVA4: batches {'EQUAL' if q['batches'] == J['BASE']['batches'] else 'OTHER'}, largest weight difference {same(L(f + '.pt'), W['BASE']):.2e}"
    print(s, 'STOP: ' + ', '.join(bad) if bad else 'OK', '| pod log (equal, near, other)', J['BASE']['match'], '| last losses', {a: round(J[a]['loss'], 4) for a in A}, '| seconds', round(J['BASE']['sec']), note, flush=True); return not bad
if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ftr; R2, px, a2, _ = ftr.Q.frozen(); stem = lambda s: ftr.Q.reader(s, px, a2, torch).state_dict()
    sys.exit(0 if all([one(sys.argv[1], int(sys.argv[2]), int(s), stem) for s in sys.argv[3:]]) else 1)
