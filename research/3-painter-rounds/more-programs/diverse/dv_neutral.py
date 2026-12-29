"""lab diverse dv_neutral.py: check (a') ON-PATH NEUTRAL IDENTITY (the checker, 13:5x). TEST ONLY: never in DIALS_*.json, never in dv_run.
Forces duo_dv's ON path (info['off'] = False) with every dial neutral (dv.OFF: SP off, SS = SR = SW = 0, P off, Dc None, Dq = Eb = Tv = Tz = Xlam = 0), so every pair goes through
k_of, the partner kb with its iqr ratio, e4_of and fe3_dv instead of X15.s4_of / fe2x. dv.py is NOT edited: the flag is set on the info dict install() returns (the same dict duo_dv reads).
Then dv_stream.make's own loop: 200 batches per level -> STREAM_<side>_L<L>_NEU_h0.steplog.json, compared with the (a) references by (258) 2 (dv_stream.py cmp).
"""
import os, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
import dv_stream as DS
import dv_measure as DM
dv = DM.dv; _orig = dv.install
def install_neutral(pool, ink, px, X15, D, log=None):
    dv.is_off(dict(dv.OFF, **D)) or sys.exit('dv_neutral: dials must all be neutral')
    info = _orig(pool, ink, px, X15, D, log); info['off'] = False; info['forced_on_neutral'] = True; return info
dv.install = install_neutral
# run-time proof that the on path carried the pairs (the checker, 14:1x): count fe3_dv (on path) vs X15.fe2x / X15.s4_of (bypass) calls; duo_dv looks all three up at call time
CNT = dict(fe3_dv=0, fe2x=0, s4_of=0); INFOS = []
def _count(name, fn):
    def g(*q, **kw): CNT[name] += 1; return fn(*q, **kw)
    return g
_inst2 = dv.install
def install_logged(*q, **kw):
    info = _inst2(*q, **kw); INFOS.append(dict(off=info['off'], forced_on_neutral=info.get('forced_on_neutral', False), dials_md5=info['dials_md5'])); print('install info', INFOS[-1], flush=True); return info
dv.install = install_logged
if __name__ == '__main__':
    cell, outd, levels = sys.argv[1], sys.argv[2], sys.argv[3:]; os.makedirs(outd, exist_ok=True)
    neu = f'{outd}/DIALS_NEUTRAL.json'; side = DM.DR.CELLS[cell]['side']
    os.path.exists(neu) or json.dump(dict(side=side, dials=dict(dv.OFF), note='(a\') test only: all dials neutral; the on path is forced by dv_neutral.py'), open(neu, 'w'), indent=1)
    X15 = DM.DR.X15; dv.fe3_dv = _count('fe3_dv', dv.fe3_dv); X15.fe2x = _count('fe2x', X15.fe2x); X15.s4_of = _count('s4_of', X15.s4_of); per = {}
    any(os.path.exists(f'{outd}/STREAM_{side}_L{L}_{x}_h0.steplog.json') for L in levels for x in ('D', 'NEU')) and sys.exit('dv_neutral: output exists')
    DS.make(cell, neu, outd, [f'{L}:D:0' for L in levels]); calls = dict(CNT); print('calls during the run (both levels)', calls, flush=True); per = {L: calls for L in levels}
    for L in levels:
        f = f'{outd}/STREAM_{side}_L{L}_D_h0.steplog.json'; J = json.load(open(f)); J.update(arm=f'{cell}:NEU', off=False, forced_on_neutral=True, note=J['note'] + "; (a') on path forced, dials neutral (dv_neutral.py)")
        J['run_proof'] = dict(install_infos=INFOS, calls_both_levels=per[L], on_path=bool(per[L]['fe3_dv'] > 0 and per[L]['fe2x'] == 0 and per[L]['s4_of'] == 0)); J['code']['dv_neutral'] = md5f(os.path.abspath(__file__)); g = f'{outd}/STREAM_{side}_L{L}_NEU_h0.steplog.json'; json.dump(J, open(g, 'w'), default=float); os.remove(f); print(os.path.basename(g), md5f(g), flush=True)
