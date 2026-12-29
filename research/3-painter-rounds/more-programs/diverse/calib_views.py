"""lab diverse calib_views.py: (281f) calibration views for several candidate dials files from ONE build (dv_measure's Painter / views, unchanged): the U arm (dials off) once, then each
candidate's D arm, on the calibration draws k K0..K1 (separate from (d)'s fresh draws k 0..999). Writes out/VIEWS_<TAG>_<cand>.json + _canon.npy in dv_measure's format (U + D views), so dv_grade /
"""
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import dv_measure as DM
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def main():
    side, tag, k0, k1, files = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]; t = time.time()
    P = DM.Painter(side, files[0]); DR = DM.DR
    def run(arm):
        V, Cn = [], []; P.set(arm)
        for k in range(k0, k1):
            for i in range(2):
                for o in P.views(P.pair(k, i), arm): o.update(k=k, pair=i); Cn.append(o.pop('_canon')); V.append(o)
        return V, Cn
    P.Don, P.dmd5 = DR.load_dials(files[0], False, DR.CELLS[P.cell]['side']); P.set('D'); t0 = time.time(); [P.pair(99000 + q, 0) for q in range(4)]; print(f'D smoke: 4 pairs {time.time() - t0:.1f} s', flush=True)
    VU, CU = run('U'); print(f'U done: {len(VU)} views; {time.time() - t:.0f} s', flush=True)
    for fd in files:
        cand = os.path.basename(fd)[:-5].split(f'DIALS_{side}_', 1)[-1]; f = f'{DM.OUT}/VIEWS_{tag}_{cand}'
        if os.path.exists(f + '.json'): print('exists', f); continue
        P.Don, P.dmd5 = DR.load_dials(fd, False, DR.CELLS[P.cell]['side']); VD, CD = run('D'); V, Cn = VU + VD, CU + CD
        np.save(f + '_canon.npy', np.stack(Cn).astype(np.float32))
        J = dict(views=V, side=side, cell=P.cell, dials=P.Don, dials_file=P.dmd5, arms=['U', 'D'], k0=k0, k1=k1, seed=DM.SEED, sm=int(P.sm), F=P.F, code=dict(dv_measure=md5f(DM.__file__), calib_views=md5f(os.path.abspath(__file__))) | DR.code(),
                 canon=md5f(f + '_canon.npy'), sec=time.time() - t, info_dv=P.info_dv if isinstance(P.info_dv, dict) else None)
        json.dump(J, open(f + '.json.tmp', 'w'), default=lambda v: v.tolist() if hasattr(v, 'tolist') else (None if v is None else float(v) if isinstance(v, (np.floating, np.integer)) else str(v))); os.replace(f + '.json.tmp', f + '.json')
        print(f'VIEWS_{tag}_{cand}.json {md5f(f + ".json")}; {len(V)} views; {time.time() - t:.0f} s', flush=True)
if __name__ == '__main__': main()
