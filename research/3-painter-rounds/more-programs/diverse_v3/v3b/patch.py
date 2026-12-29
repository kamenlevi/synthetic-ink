f='LABS/diverse_v3/v3b/dv.py'; s=open(f).read()
def r(a,b):
    global s; assert s.count(a)==1,(s.count(a),a); s=s.replace(a,b)
r("SF=None, TX=None, Pm=1.0, Pw=0.0, Sc=1.0)","SF=None, TX=None, Pm=1.0, Pw=0.0, Sc=1.0, Fs=None, Fj=0, Tm=None, DF=False)")
r("'Pm', 'Pw', 'Sc')     #","'Pm', 'Pw', 'Sc', 'Fs', 'Fj', 'Tm', 'DF')     #")
r("D['Pw'] == 0 and D['Sc'] == 1\n","D['Pw'] == 0 and D['Sc'] == 1 and D['Fs'] is None and D['Tm'] is None\n")
r("D['Pw'] != 0 or D['Sc'] != 1\n","D['Pw'] != 0 or D['Sc'] != 1 or D['Fs'] is not None or D['Tm'] is not None\n")
r("    if D['Tz']: p['z']","    if D['Tm'] is not None: p['m'] = float(D['Tm'])                                                               # v3b Tm: fixed texture share m (1 = purely multiplicative paint: the host's own contrast is kept)\n    if D['Tz']: p['z']")
r("MODS = {}\n",'''def far_frag(lab_item):
    """v3b DF: does the item carry a detached fragment that the context row would count? (K off the own component dilated 5 x 5, inside the own component's box +- CLEAR px: difftable's own definition)"""
    K = np.asarray(lab_item) == 1; o = own_comp(K); ys, xs = np.nonzero(o); c = np.zeros(K.shape, bool); c[max(ys.min() - CLEAR, 0):ys.max() + CLEAR + 1, max(xs.min() - CLEAR, 0):xs.max() + CLEAR + 1] = True
    return bool((K & ~o & ~cv2.dilate(o.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & c).any())
def surf_e3(B, K):
    """v3b Fs 'E3': difftable.SurfE.surface, re-typed (= efree.surface): the layer of the steepest change of the bare host's mean depth profile under K, rounded: the frame on which real Paris4 letters are filed (tr2's surface)"""
    from scipy import ndimage as ndi
    v = ndi.gaussian_filter1d(np.asarray(np.asarray(B, np.float64)[:, K].mean(1), float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return int(round(float(k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.))))
MODS = {}
''')
r("def trim_typical(its, lab, comp, dt, sc=None, knn=10):","def trim_typical(its, lab, comp, dt, sc=None, knn=10, frag=False):")
r("        d = dict(cls=ci, n=len(g), kept=int(len(keep))",'''        if frag:          # v3b DF: trim within strata (components whose items mostly carry a far fragment / the rest), so the class's fragment share, hence context share, is kept
            fl = np.array([np.mean([far_frag(lab[i]) for i in x]) >= .5 for x in g]); dr = [q_[np.argsort(s_c[q_], kind='stable')][len(q_) - min(int(round(dt * len(q_))), len(q_) - 1):] for q_ in (np.flatnonzero(fl), np.flatnonzero(~fl)) if len(q_) > 1]
            drop = np.sort(np.concatenate(dr)).astype(int) if dr else np.zeros(0, int); keep = np.setdiff1d(np.arange(len(g)), drop)
        d = dict(cls=ci, n=len(g), kept=int(len(keep))''')
r("        d['sign_ok'] = None if","        if frag: d['frag'] = dict(share_all=float(fl.mean()), share_kept=float(fl[keep].mean()))\n        d['sign_ok'] = None if")
r("float(D['DT']), sc=np.asarray(ink.sc))","float(D['DT']), sc=np.asarray(ink.sc), frag=bool(D['DF']))")
r("    spots = Spots(s, ink) if D['P'] else None\n","    D['Fs'] in (None, 'E3') or (_ for _ in ()).throw(AssertionError('dv: Fs'))\n    spots = Spots(s, ink) if D['P'] else None\n")
r("sa_, sb_ = e4_of(w, ty, tx, Ka), e4_of(w, ty, tx, Kb)\n",'''sa_, sb_ = e4_of(w, ty, tx, Ka), e4_of(w, ty, tx, Kb)
                    if D['Fs'] == 'E3':          # v3b Fs / Fj: the letter sits on real's own filed frame (surface of the bare host under K) + Fj layers; a letter without an E4 ring stays unpainted, as before
                        sa_, sb_ = (surf_e3(B, Ka) + int(D['Fj']) if sa_ >= 0 else -1), (surf_e3(B, Kb) + int(D['Fj']) if sb_ >= 0 else -1)
''')
open(f,'w').write(s)
