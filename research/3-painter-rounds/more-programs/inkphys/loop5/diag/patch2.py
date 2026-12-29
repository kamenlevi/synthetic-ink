def sub(f, prs):
    s = open(f).read()
    for a, b in prs: assert s.count(a) == 1, (f, s.count(a), a[:70]); s = s.replace(a, b)
    open(f, 'w').write(s)
s = open('device.py').read(); a = s.index("    md5f(REH).startswith('c10b2170')"); b = s.index("    return {k: 'PASS'"); s = s[:a] + "    if mock(D): out |= takeover(D)\n" + s[b:]
a = s.index("def check(D, vs, halves):"); s = s[:a] + '''def takeover(D):
    """rehearsal only (the judge 10:03:56 A, 12:43): d1 of revision 4's rehearsal holds here while the network, the training code, the start weights and the real letters are the same; the final word's letters are others, so it trains its own d1 copies"""
    md5f(REH).startswith('c10b2170') or stop('d1: not the posted reading'); R = json.load(open(REH)); d1 = {k: x for k, x in R['device'].items() if k.startswith('d1')}
    len(d1) == 8 and all(R['code'][q] == md5f(f'{HERE}/{q}.py') == md5f(f'{OLD}/{q}.py') for q in ('cnn3', 'fitcnn')) and all(md5f(f'{HERE}/{q}') == md5f(f'{OLD}/{q}') for q in ('PRE.pt', 'crops/REAL_P4A_LOOP.npz', 'crops/REAL_P4B_LOOP.npz')) or stop('d1: other code or other real letters')
    for h in ('P4A', 'P4B'):
        for k in ('REAL', 'PLANT'): x, y = np.load(f'{OLD}/mock1/F_{k}_{h}.npz'), np.load(f'{D}/F_{k}_{h}.npz'); set(x.files) == set(y.files) and all(np.array_equal(x[c], y[c], equal_nan=x[c].dtype.kind == 'f') for c in x.files) or stop(f'd1: F_{k}_{h}.npz differs from revision 4\\'s rehearsal')
    return {k.replace('d1', 'd1 (taken over)', 1): x == 'PASS' for k, x in d1.items()}
''' + s[a:]; open('device.py', 'w').write(s)
sub('device.py', [
 ("d1 is taken over from the full-size rehearsal of revision 4 (../loop/mock1, READ c10b2170: the same cnn3.py, fitcnn.py, start weights and real letters, other seeds), and those CPU copies are not trained again. The rehearsal of revision 5 (mock6) runs d2 and d4; the final word runs d2, d3 and d4 on its own letters.\nA cell's AUC = the mean over its seeds, the number the round reads.",
  "The rehearsal of revision 5 (mock6) runs d2 and d4 and takes d1 over from revision 4's rehearsal (../loop/mock1, READ c10b2170; see takeover). The final word runs d1 to d4 on its own letters.\nA cell's AUC = the mean over its seeds, the number the round reads; for d1 the first 4 repeats of each real-only cell, on both devices."),
 ("not real(t) and not mock(os.path.dirname(os.path.abspath(tasks))) and (half, t['frame']) == CELL)]", "not mock(os.path.dirname(os.path.abspath(tasks))) and (int(t['id'].split('|')[2]) < 4 if real(t) else (half, t['frame']) == CELL))]")])
sub('reh.py', [("CODE = ('common.py', 'crops_loop.py', 'feat.py', 'bal.py', 'fit.py', 'cnn3.py', 'fitcnn.py', 'PRE.pt', 'read.py', 'round.py', 'device.py', 'final.py', 'loop.sh', 'run.sh')", "CODE = ('common.py', 'feat.py', 'bal.py', 'fit.py', 'cnn3.py', 'fitcnn.py', 'PRE.pt', 'read.py', 'round.py', 'device.py')          # every file that makes or reads a score; final.py refuses to start if one of them has changed since")])
sub('the test page.head.md', [
 ("6. **Device check d1 is taken over** from revision 4's rehearsal (READ c10b2170), only while the CNN code, start weights and real letters are the same by md5.", "6. **Device check d1:** the rehearsal takes it over from revision 4's rehearsal (READ c10b2170), only while the CNN code, start weights and real-letter files are unchanged (the judge 10:03:56, 12:43). The final word's letters are others, so it runs d1 itself, on the first 4 repeats of each real-only cell."),
 ("within .02 (taken over);", "within .02;"),
 ("final.py starts only if it says PASS and no code file has changed since.", "final.py starts only if it says PASS and no file that makes or reads a score has changed since.")])
