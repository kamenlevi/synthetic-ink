"""lab p4mirror ref_log.py: the REFERENCE step log of a FROZEN trainer (train3p4.py f77560fd or train3p40.py 0d0a9957), for the mirror trainers' identity controls.
The frozen file's own bytes run as __main__ (runpy.run_path, md5 asserted); the ONLY change is that the a2 module's train function (from A.frozen()) is wrapped by mlog.logged_train (train3p4fl 29ac917a's lines),
so the first LOG batches (md5 / sum / shape / dtype of x, y) and step losses are logged exactly as train3p4fl does. After --stop-after steps the log is written and the process exits (no weights).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, hashlib, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
FROZEN = {'train3p4.py': 'f77560fdd905f404080d240f1d96c3fa', 'train3p40.py': '0d0a9957039adb2df97244157b720cdf'}
fz, lg, n, stop = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); assert sys.argv[5] == '--' and stop > 0
assert FROZEN.get(os.path.basename(fz)) == md5f(fz), 'REFUSED: not a frozen trainer'; assert not os.path.exists(lg), 'log done already'
H = os.path.dirname(os.path.abspath(fz)); sys.path.insert(0, H); import mlog
import train3mix as X; A = X.A; _orig, _done = A.frozen, []
def frozen():
    r = _orig()
    if not _done:
        a2 = r[2]; import torch; lt = mlog.logged_train(a2, torch, n, stop); t0 = time.time()
        def train(pool, net, seed, steps, device):
            res, rows, losses = lt(pool, net, seed, steps, device)
            json.dump(dict(ref_of=os.path.basename(fz), frozen_md5=md5f(fz), argv=sys.argv[6:], log=n, stop_after=stop, torch=torch.__version__, ref_logger=md5f(os.path.abspath(__file__)), mlog=md5f(f'{HERE}/mlog.py'),
                           filed='(258) 16dd191e', batches=rows, losses=losses, sec=time.time() - t0), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
            if res is None: sys.exit(0)
            return res
        a2.train = train; _done.append(1)
    return r
A.frozen = frozen
sys.argv = [fz] + sys.argv[6:]; runpy.run_path(fz, run_name='__main__')
