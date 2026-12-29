"""lab ink0211 curve.py FOLDER: the learning curves on the pairs, by my line of 06:16 (filed before r0211d trained): beginning = mean of looks 2 to 11, end = mean of the last 10; the range is batch scatter within each ten (1.96 standard errors), not the scatter between starts."""
import sys, json, glob, numpy as np; d = f'LABS/ink0211/big/{sys.argv[1]}'
for a in ('REAL_H', 'OWN_H', 'NONE_H'):
    for f in sorted(glob.glob(f'{d}/{a}_p*.json')):
        j = json.load(open(f)); v = np.array(j['loss_by_look']['values'], float).mean(1); b, e = v[1:11], v[-10:]; c = e.mean() - b.mean(); h = 1.96 * np.sqrt(b.var(ddof=1) / 10 + e.var(ddof=1) / 10)
        print(f"{a:7s} start {f[-8:-5]} looks {len(v)} {b.mean():.3f} -> {e.mean():.3f} change {c:+.3f} [{c - h:+.3f}, {c + h:+.3f}] | thirds {[round(float(x.mean()), 3) for x in np.array_split(v[1:], 4)]}", '| falls by .05 and ends below .69:' if a == 'REAL_H' else '', (c <= -.05 and e.mean() < .69) if a == 'REAL_H' else '')
