"""Report-only instrumentation of the UNEDITED code/obs.py: its source is read, 3 bookkeeping lines are inserted (no computation of obs is changed),
and it is executed with __file__ = code/obs.py (so OUT.json, incl. provenance obs_py_md5, must be byte-identical to a plain obs.py run; checked by
the caller). Writes OUT.cov.json: per crop kind / bin / seg / win, the 6 cue values, mask coverage (cue mask mean), own-unit ink coverage and
all-ink coverage (real: teacher >= 128 in the crop; synth: planted teacher >= 128 | pre-existing teacher >= 128)."""
import sys, os, json
import numpy as np
OBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'obs.py'); src = open(OBS).read()
def ins(after, add):
    global src; assert src.count(after) == 1, after; src = src.replace(after, after + add)
ins("""        if not abs(bs[0] - b_u) <= B_TOL: rej['syn_b_mismatch'] += 1; continue\n""",
    """        global _OWN, _ALL; _OWN = lab2 == v['k']; _ALL = ink_all\n""")
ins("""            dr = rec('real', c, st, n, f'{n}|real|{u["k"]}', ci, cy, cx, mask, b, tmed=u['tmed']); s = sl(by, bx)\n""",
    """            dr['_own'] = float((lab2[sl(cy, cx)] == u['k']).mean()); dr['_all'] = float(ink128[sl(cy, cx)].mean())\n""")
ins("""                d = rec('synth', c, st, n, f'{n}|syn|{u["k"]}|{v["k"]}', ci, cy, cx, pmk, bb, tmed=v['tmed'], real_uid=f'{n}|real|{u["k"]}', **info)\n""",
    """                d['_own'] = float(_OWN[sl(cy, cx)].mean()); d['_all'] = float(_ALL[sl(cy, cx)].mean())\n""")
sys.argv = [OBS] + sys.argv[1:]; G = {'__name__': '__main__', '__file__': OBS}
exec(compile(src, OBS, 'exec'), G)
rows = [dict(kind=d['kind'], st=d['st'], seg=d['seg'], win=d['win'], cov_mask=float(d['_mask'].mean()), own=d.get('_own'), all=d.get('_all'),
             cue=[None if np.isnan(v) else float(v) for v in f]) for d, f in zip(G['data'], G['F_CUE'])]
json.dump(dict(obs_out=G['A'].out, cue_names=['bp_noise_ratio', 'empty_bins', 'edge_grad', 'hp_slope', 'hp_mlogP', 'depth_of_max'], rows=rows),
          open(G['A'].out[:-5] + '.cov.json', 'w'))
