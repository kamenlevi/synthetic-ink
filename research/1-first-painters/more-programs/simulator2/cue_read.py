# applies CUE_READING_RULE.txt (714b7447, filed before the net numbers were read) to the merged 0B released-P2 probe file; prints every net; no other reading
import sys, json, numpy as np
R = json.load(open(sys.argv[1]))['enc']
def word(rows, lab):
    above = sum(r[1] > 0 for r in rows); inc = sum(r[1] <= 0 <= r[2] for r in rows)
    return (lab if above >= 5 else 'none' if inc >= 5 else 'mixed'), above, inc
E = [R[e]['P2 minus today']['mean_ci'][:3] for e in sorted(R)]; C = [R[e]['cue on itself']['mean_ci'][:3] for e in sorted(R)]
X = [R[e]['cue, read by the P2T-fitted probe']['mean_ci'][:3] for e in sorted(R)]
print(f'{len(R)} untrained nets: ' + ', '.join(sorted(R)))
for e, a, c, x in zip(sorted(R), E, C, X): print(f'  {e}: E (P2 minus today) {a[0]:+.4f} [{a[1]:+.4f}, {a[2]:+.4f}] | C (cue on itself) {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] | context: P2-fitted probe read on the cue {x[0]:+.4f}')
we, ae, ie = word(E, 'P2 extra'); wc, ac, ic = word(C, 'extra'); mE = np.mean([r[0] for r in E]); mC = np.mean([r[0] for r in C])
print(f'E: {we} (ranges above 0: {ae} of {len(E)}; including 0: {ie}); mean {mE:+.4f}')
print(f'C: {wc} (ranges above 0: {ac} of {len(C)}; including 0: {ic}); mean {mC:+.4f}; C / E = {mC / mE:.2f}' if mE else f'C: {wc}')
if len(R) < 7: print('READING: the rule needs 7 nets -> NOT APPLICABLE (OPEN)')
elif we == 'P2 extra' and wc == 'none': print("READING: the extra is NOT the transplant by itself (real-ink grain, or its meeting with the paint)")
elif we == 'P2 extra' and wc == 'extra' and mC >= mE / 2: print("READING: the transplant alone can explain it: a WARNING for P2 as a painter (a cue real ink may not have)")
elif we == 'none': print("READING: E 'none': the 14:07 extra came from the mixed scrolls (older grain) or chance; nothing to explain")
else: print(f"READING: the rule has no word for E '{we}' with C '{wc}' (C / E {mC / mE:.2f}) -> OPEN, reported as is")
