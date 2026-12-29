"""lab finish: calibration of both range methods by simulation (synthetic, report-only).
Replicate experiments on the 76-letter / 26-place structure; places, letters and readers redrawn each time.
  near_same / near_unrel: truth ON the bar (P = .8 R), places shared / unrelated -> item 1 should pass in at most 2.5 % (one-sided 97.5 % end).
  same / unrel: P truly equals R -> the pass rate IS the power; compare with each method's predicted power.
"""
import json, sys, time
import numpy as np
sys.path.insert(0, 'LABS/LAB_PURITY_0211/finish/code'); import cross_rule59 as X, finish_score as S, finish_synth as Y
def build(LT, mu, sp, sl, sr, so, f, shared, seed, cells=('1A', '1B'), k=3):
    r = np.random.default_rng(seed); pl = np.array([x[1] for x in LT]); up = sorted(set(pl)); L = len(LT); keys = [f'{c}:{s}' for c in cells for s in range(1, k + 1)]
    def tau(): u = dict(zip(up, r.normal(0, sp, len(up)))); return mu + np.array([u[p] for p in pl]) + r.normal(0, sl, L)
    tR = tau(); tP = tR if shared else tau(); out = {}
    for g, t, ff in (('R', tR, 1.), ('P', tP, f)):
        seam = np.clip(r.normal(.5, .05, (len(keys), L)), 0, 1); out[g] = (np.clip(seam + ff * (t + r.normal(0, so, (len(keys), 1)) + r.normal(0, sr, (len(keys), L))), 0, 1), seam)
    return keys, out, pl, np.array([x[2] for x in LT])
if __name__ == '__main__':
    n = int(sys.argv[1]); cases = sys.argv[2].split(',') if len(sys.argv) > 2 else ['near_same', 'near_unrel', 'same', 'unrel']
    D = {'near_same': (.8, True), 'near_unrel': (.8, False), 'same': (1., True), 'unrel': (1., False)}; Q = S.g33(); LT = Y.letters(); res = {}; t0 = time.time()
    for c in cases:
        f, sh = D[c]; pa, pb, pwa, pwb = [], [], [], []
        for i in range(n):
            keys, out, pl, cls = build(LT, .15, .03, .08, .03, .01, f, sh, 97000 + 1000 * list(D).index(c) + i); A = X.rule_way(keys, out, pl)
            VP, VR = out['P'][0] - out['P'][1], out['R'][0] - out['R'][1]; O = S.read(Q, np.array([str(j) for j in range(len(pl))]), cls, pl, VP, VR, keys, keys, 'places')
            pa.append(A['T'][1] > 0); pb.append(O['item1']); pwa.append(A['power']); pwb.append([O['power']['same_places'], O['power']['unrelated_places']])
        pa, pb = np.mean(pa), np.mean(pb); se = lambda p: np.sqrt(max(p * (1 - p), 1 / n) / n)
        res[c] = dict(reps=n, pass_factory=pa, pass_finish=pb, se_factory=se(pa), se_finish=se(pb), predicted_power_factory=np.mean(pwa, 0).tolist(), predicted_power_finish=np.mean(pwb, 0).tolist())
        print(f"{c:11s} {n} reps: item 1 passes  PAINTERS way {100 * pa:5.1f} % (+-{100 * se(pa):.1f})  finish_score {100 * pb:5.1f} % (+-{100 * se(pb):.1f})   | predicted power same/unrel: PAINTERS {100 * np.mean(pwa, 0)[0]:.0f}/{100 * np.mean(pwa, 0)[1]:.0f} %, finish {100 * np.mean(pwb, 0)[0]:.0f}/{100 * np.mean(pwb, 0)[1]:.0f} %  ({time.time() - t0:.0f} s)", flush=True)
    json.dump(res, open(f'LABS/LAB_PURITY_0211/finish/dry/CROSS_COVERAGE_{n}.json', 'w'), indent=1)
