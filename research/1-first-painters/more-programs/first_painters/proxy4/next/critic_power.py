""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import kit3 as K
if __name__ == '__main__':
    d, out, v = sys.argv[1:4]; T = K.load(d, 'FIT'); R = K.critic(d, T['J'], [f'{H}/v3_zero.py'], {'TUNE': [dict(k=0.)], 'DEV': [dict(k=0.)]}, tuple(v.split(',')), 3); print(len(T['J']), 'pairs, FIT places. Diagnosis only. .5 = the critic cannot tell the two apart.')
    for a, k, r in R: print(f"{a:7s} {'painter v2 against real' if k == 'before' else 'BARE papyrus against real'}: {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]")
    json.dump(R, open(out, 'w'), default=float)
