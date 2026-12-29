"""t_neff.py START: how evenly are the letters used? (the lead 22 Dec 12:49:15; lab scale128's neff.py) Counted from mt.py's own draws of all 1,000 steps, 8 pairs each: how many equally used letters the crops are worth = (sum n)^2 / sum n^2, how often the most used one comes up, and the same for the untouched bare spots. Paris 4 crops only; the 16 public crops of a step are the same in every arm. No reader, no score"""
import sys; sys.path.insert(0, 'LABS/moveteach/code'); import numpy as np, mt as T; from collections import Counter; O = T.O; s = int(sys.argv[1]); m = T.Mix(s, O.Nothing(), O.bare_rule(), None, 'A'); m.sets['160'] = T.sets(s)[160]; m.wins.setdefault('160', [w for w in sorted(set(m.win[m.sets['160']])) if m.B[w]])
worth = lambda c: sum(c.values()) ** 2 / sum(v * v for v in c.values()); ARM = {40: 'OWN40, M1, M4, M16, M64, MNEW, BOTH, TWIN (outlines)', 160: 'OWN160', 551: 'OWN551, MNEW551'}
for n in (40, 160, 551):
    L, B = Counter(), Counter()
    for k in range(1000):
        for j in range(8): i, *_, e = m.draw(n, k, j); L[i] += 1; B[id(e[0][0])] += 1
    print(f'start {s}, set of {n} letters ({ARM[n]}): 8,000 crops on {len(L)} letters, worth {worth(L):.0f} equal ones; most used letter {max(L.values())} times, middle {int(np.median(list(L.values())))}, never used {len(m.sets[str(n)]) - len(L)}; untouched bare spots: {len(B)} used, worth {worth(B):.0f}, most used {max(B.values())} times', flush=True)
