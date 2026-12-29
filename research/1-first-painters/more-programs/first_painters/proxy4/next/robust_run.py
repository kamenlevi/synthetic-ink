"""Runs a reading script's __main__ UNCHANGED, with the frozen px.infer made fault-tolerant against today's sporadic MPS faults (16:01-16:24 and 16:50-17:22; diag/IN_B: one map differed
inside one process): every call computes the map TWICE; if the two are identical (NaN-equal) that map is used; else a THIRD time, and the map two of the three agree on is used; three different maps
-> STOP. Nothing else changes: same inputs, weights, code, statistics. A fault-free call returns exactly what px.infer returns, so integrity against AVGREAD is still exact.
Counts (calls, disagreements, settled) are printed at the end and written to ROBUST_FAULTS_<script>_<time>.json in data/teach/diag.
"""
import atexit, json, os, runpy, sys, time, numpy as np; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import read_mix as R
R.A.frozen(); import px; _inf = px.infer; C = dict(calls=0, disagreements=0, settled=0, started=time.strftime('%F %T'))
def infer(*a, **k):
    C['calls'] += 1; m1 = _inf(*a, **k); m2 = _inf(*a, **k)
    if np.array_equal(m1, m2, equal_nan=True): return m1
    C['disagreements'] += 1; m3 = _inf(*a, **k); print(f'ROBUST: maps disagreed at call {C["calls"]}; third map computed', flush=True)
    if np.array_equal(m1, m3, equal_nan=True) or np.array_equal(m2, m3, equal_nan=True): C['settled'] += 1; return m3
    R.stop('ROBUST: three different maps for one call')
px.infer = infer
def done():
    C['ended'] = time.strftime('%F %T'); C['script'] = sys.argv[0]; print('ROBUST COUNTS:', json.dumps(C), flush=True)
    d = 'LABS/first_painters/data/teach/diag'; json.dump(C, open(f'{d}/ROBUST_FAULTS_{os.path.basename(sys.argv[0])}_{time.strftime("%H%M%S")}.json', 'w'))
atexit.register(done); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')
