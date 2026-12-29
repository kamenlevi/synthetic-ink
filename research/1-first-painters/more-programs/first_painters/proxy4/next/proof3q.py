"""AMENDMENT to PLAN_PROOF2 (after step 1's weak yardstick, before any paint reader saw a real letter): the ONE reading of the paint readers with the new first question.
DECIDES  do paint-trained 3D readers find REAL 0814 ink moved away from its place? [P, INK AWAY FROM PLACE], all three cells (SEL + H1A + H1B, 40 effective places), 'places', 97.5 % ends: lower end above 0.
GATE     the real-ink readers' own line on THEIR letters must have its lower end above 0, else STOP before a paint score is opened: a miss would say nothing.
BESIDE   P - R and [P - .8 R] on the letters, cells and seeds both have; every line of proof3d.lines. No new estimator: proof3d's load, table, est, lines.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import proof3d as P3; I = 'INK AWAY FROM PLACE'; ln = P3.ln
def main(outr, sealr, outp, sealp, res):
    os.path.exists(res) and P3.stop('the paint readers are read once'); R, v, pw = P3.yard(outr, sealr); v[0] - v[1] > 0 or P3.stop('GATE: real-ink readers are not shown to find moved ink here; no paint score was opened')
    P = P3.load(outp, sealp); set(P) == {'0B', '1A', '1B'} and set(P) >= set(R) or P3.stop('cells differ'); [(sorted(P[c]) == sorted(R[c]) or P3.stop('other seeds')) and [(P[c][s]['letter'] == R[c][s]['letter']).all() or P3.stop('other letters') for s in R[c]] for c in R]
    print(f'\nPAINT-TRAINED READERS, cells {sorted(P)}, real 0814 letters moved away from their place; 97.5 % ends. {P3.TAG}'); rp = P3.lines(P, 'P'); b = rp['pooled']; ok = b[0] - b[1] > 0; o = {}
    for t, f in (('P - R', 1.), ('P - 0.8 x R', P3.BAR)): p, N, D = P3.table({c: {s: dict(P[c][s], X=P[c][s]['X'] - f * R[c][s]['X']) for s in R[c]} for c in R}, I); o[t] = P3.est(N, D); print(f'  [{t}] on the letters both read ({int(N.sum())}, cells {sorted(R)}): {ln(o[t])}')
    w = 'FINDS IT (development): paint-trained readers find real 0814 ink away from its place, above chance' if ok else 'BELOW CHANCE: audit first' if b[0] + b[1] < 0 else 'NOT SHOWN: paint-trained readers are not shown to find real 0814 ink'; print(f'  DECIDES {ln(b)}\n  WORD: {w}. A small painting trace is learned too, about a sixth of the paint\'s own gain. Never DONE, never "as good as real labels".')
    json.dump(dict(R=v[:3], P=b[:3], beside={k: z[:3] for k, z in o.items()}, power_parity=pw, word=w, code=P3.A.md5f(os.path.abspath(__file__)), proof3d=P3.A.md5f(P3.__file__)), open(res, 'w'), indent=1)
if __name__ == '__main__': main(*sys.argv[1:6])
