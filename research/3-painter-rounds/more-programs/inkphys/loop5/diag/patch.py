import re
def sub(f, prs):
    s = open(f).read()
    for a, b in prs: assert s.count(a) == 1, (f, s.count(a), a[:70]); s = s.replace(a, b)
    open(f, 'w').write(s)
sub('round.py', [
 ("NG, NC, RG, RC, RATIO = 5, 3, 12, 12, 2;", "NG, NC, RG, RC, RATIO = 5, 3, 24, 24, 2;"),
 ("def seed0(rd):", "def lean(rd): return os.path.basename(os.path.normpath(rd)).startswith(('final', 'mock'))          # the final word and its rehearsal: no ranked gaps, no 104-feature print (no painter change may be tuned on the odd places, the judge 12:35:07)\ndef seed0(rd):"),
 ("            for s in range(2): add(f'{v}:filed104'", "            for s in range(0 if lean(rd) else 2): add(f'{v}:filed104'"),
 ("            for g, fs in G.items():\n", "            for g, fs in ({} if lean(rd) else G).items():\n"),
 ("== RG or stop('12 real-against-real repeats expected')", "== {'gbm': RG, 'cnn': RC}[fam] or stop('24 real-against-real repeats expected')"),
 ("        for h in halves:\n            for fr in FR: c = Cell(C_[h, 'gbm', fr][1]['gbm', f'{v}:filed104', fr]", "        if lean(rd): continue\n        for h in halves:\n            for fr in FR: c = Cell(C_[h, 'gbm', fr][1]['gbm', f'{v}:filed104', fr]"),
])
sub('device.py', [
 ("A round takes d1 from the full-size rehearsal (mock1: the same code, the same real letters, other seeds) and does not train those CPU copies again; the rehearsal runs d1 to d4 itself.\nA cell's AUC = the mean over its seeds, the number the round reads; for d1 the first 4 repeats of each real-only cell, on both devices.",
  "d1 is taken over from the full-size rehearsal of revision 4 (../loop/mock1, READ c10b2170: the same cnn3.py, fitcnn.py, start weights and real letters, other seeds), and those CPU copies are not trained again. The rehearsal of revision 5 (mock6) runs d2 and d4; the final word runs d2, d3 and d4 on its own letters.\nA cell's AUC = the mean over its seeds, the number the round reads."),
 ("REH = f'{HERE}/mock5/READ_near_same.json'", "OLD = f'{LB}/inkphys/loop'; REH = f'{OLD}/mock1/READ_near_same.json'"),
 ("mock(os.path.dirname(os.path.abspath(tasks))) and int(t['id'].split('|')[2]) < 4 if real(t) else (half, t['frame']) == CELL)]", "not real(t) and not mock(os.path.dirname(os.path.abspath(tasks))) and (half, t['frame']) == CELL)]"),
])
s = open('device.py').read(); a = s.index("    if not mock(D):"); b = s.index("    return {k: 'PASS'"); s = s[:a] + """    md5f(REH).startswith('c10b2170') or stop('d1: not the posted reading'); R = json.load(open(REH)); d1 = {k: x for k, x in R['device'].items() if k.startswith('d1')}          # all 8 real-only cells, on this same network, training code, start weights and real letters
    len(d1) == 8 and all(R['code'][q] == md5f(f'{HERE}/{q}.py') == md5f(f'{OLD}/{q}.py') for q in ('cnn3', 'fitcnn')) and all(md5f(f'{HERE}/{q}') == md5f(f'{OLD}/{q}') for q in ('PRE.pt', 'crops/REAL_P4A_LOOP.npz', 'crops/REAL_P4B_LOOP.npz')) or stop('d1: other code or other real letters'); out |= {k.replace('d1', 'd1 (rehearsal of revision 4)', 1): x == 'PASS' for k, x in d1.items()}
""" + s[b:]; open('device.py', 'w').write(s)
sub('mock_e2e.py', [("the same letters turned by 90 degrees (np.rot90, lossless)", "the same letters turned by 180 degrees (np.rot90 twice, lossless; it leaves all 110 features as they are, diag/turn.log)"), ("np.rot90(D[k], 1, (-2, -1))", "np.rot90(D[k], 2, (-2, -1))")])
