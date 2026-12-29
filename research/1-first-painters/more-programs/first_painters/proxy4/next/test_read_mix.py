""""""
import sys, numpy as np, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import read_mix as R
P, L, C = R.letters(*sys.argv[1:4], False); rng = np.random.default_rng(1); pe = {p: rng.normal(0, .03) for p in {e['place'] for e in L}}
def world(plant, bright):
    S = {}
    for x in R.ARMS:
        for s in R.SEEDS:
            o = []
            for e in L:
                z = list(rng.normal(.5, .05, len(e['near']))); br = np.array(e['bright'][:len(z)]); z = [q + bright * (x == 'MX') * (np.argsort(np.argsort(br))[k] - (len(z) - 1) / 2) for k, q in enumerate(z)]; own = .5 + .05 + pe[e['place']] + rng.normal(0, .08) + plant * (x == 'MX') + .03 * (x == 'MS')
                o.append((own, float(np.mean(z)), z))
            S[f'T3__{x}__0B__s{s}'] = o
    return S
for tag, pl, br in (('NULL (no effect planted)', 0, 0), ('MX +.03 planted', .03, 0), ('MX -.03 planted', -.03, 0), ('MX brightness preference +.05 planted on bare sites', 0, .05)):
    J, out = R.lines(L, world(pl, br), C); print('##', tag); print('\n'.join(q for q in out if 'MX - MB' in q or 'CONTROL' in q or 'MS - M' in q))
