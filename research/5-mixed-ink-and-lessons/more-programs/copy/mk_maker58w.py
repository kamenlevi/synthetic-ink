"""maker58u.py d2a7c338 -> maker58w.py: the judge's way of 20:23 (the test rules, amendment 3): the stroke keeps a WIDE RIM of its own papyrus, whole to 36 px from the ink, gone at 56. What must follow from that, and nothing else:
 (1) under the whole part the ground is hidden, so there it need only be open and allowed; under the fade it must be bare as before
 (2) the twin's patch must be bare under the whole part (that is taught as bare); under the fade it need only be open and free of ink
 (3) the ground in sight is what lies outside the outline (before: 26 to 60 px from the ink); where fewer than 12 blocks of it are seen the pair has no ground gap: its ground stays unknown, and such a place is taken only when no other is left"""
import hashlib; H='LABS/copy'; md=lambda s: hashlib.md5(s.encode()).hexdigest(); s=open(f'{H}/maker58u.py').read(); assert md(s)=='d2a7c338fc2473ad284565e6b6aed428'
def r(a,b):
    global s; assert s.count(a)==1,(s.count(a),a[:70]); s=s.replace(a,b)
r("SOFT, SPACE = 128, 17, 16, 16, 24, 12, 8,","SOFT, SPACE = 128, 17, 16, 36, 56, 12, 8,")
r("k = small(a > 0).any((1, 3)).astype(np.float32); o = []","k = small(a >= 1).any((1, 3)).astype(np.float32); k2 = small(a > 0).any((1, 3)).astype(np.float32) - k; o = []")
r("m = cv2.matchTemplate(s.quarter, k, cv2.TM_CCORR); y, x = np.nonzero(m >= k.sum() - .5)","m = cv2.matchTemplate(s.quarter, k, cv2.TM_CCORR) + (cv2.matchTemplate(s.quiet, k2, cv2.TM_CCORR) if k2.any() else 0); y, x = np.nonzero(m >= k.sum() + k2.sum() - .5)")
r("s.quarter = b.astype(np.float32);","s.quarter = b.astype(np.float32); s.quiet = (s.open & (s.b != 1))[:h, :w].reshape(h // 4, 4, w // 4, 4).all((1, 3)).astype(np.float32);")
r("sight = small((di > 26) & (di < 60)).all((1, 3)).astype(np.float32)","sight = small(a <= 0).all((1, 3)).astype(np.float32)")
r("Q = W.spots(foot.astype(np.float32),","Q = W.spots(small((a > 0) & (a < 1)).any((1, 3)).astype(np.float32),")
r("                if t_ < 12: continue\n","                blind = t_ < 12; t_ = max(t_, 1)\n")
r("q_ = (M_ * w_).sum((2, 3)) / t_; f_ = float(apart(q_, H)); s_ = (q_ - H)[0, 10:16]; good.append((f_, i, oy, ox, g, m[e], gi, f_, s_))","q_ = (M_ * w_).sum((2, 3)) / t_; f_ = 0. if blind else float(apart(q_, H)); s_ = np.zeros(6) if blind else (q_ - H)[0, 10:16]; good.append((1e3 if blind else f_, i, oy, ox, g, m[e], gi, f_, s_))")
r("_, i, oy, ox, g, m, gi, far, s0 = min(good","hid, i, oy, ox, g, m, gi, far, s0 = min(good"); r("KEPT.append(bool(abs(s0.mean()) <= 3 and abs(s0).max() <= 6))","KEPT.append(bool(hid < 1e3 and abs(s0.mean()) <= 3 and abs(s0).max() <= 6)); BLIND.append(hid >= 1e3)")
r("KEPT = []\ndef make","KEPT, BLIND = [], []\ndef make"); r("'of', len(KEPT), 'pairs');","'of', len(KEPT), 'pairs; no ground in sight in', sum(BLIND));")
r("third branch with the cure of 23 Dec 19:39:55'","amendment 3 (79f6f9de): wide rim 36 and 56 px, new ground unknown but for the cure of 23 Dec 19:39:55'")
i=s.index('"""')+3; s=s[:i]+"maker58w.py (lab copy): WIDE RIM, see mk_maker58w.py for the three things that follow from it. Before that: "+s[i:]
open(f'{H}/maker58w.py','w').write(s); print('maker58w.py',md(s)); g=open(f'{H}/grain58u.py').read(); assert g.count('import maker58u as K')+g.count('maker58u as K')>=1; g=g.replace('maker58u as K','maker58w as K'); open(f'{H}/grain58w.py','w').write(g); print('grain58w.py',md(g))
