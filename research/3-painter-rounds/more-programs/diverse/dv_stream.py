"""lab diverse dv_stream.py: the D batch streams for checks (a) identity and (b) determinism of (281) 3, WITHOUT training (batches only; (258) 2's rule is on batches).
One build per process (dv_run.build, the trainer's own function), then for each requested (level, arm, helpers): the batch object of that level over the build's real pool and swap pool,
  level 1 = the build's own MixB (U1R0 / DVA1 base), level 4 = N.MixD(real, paint, sm, 8, 8, 8) (train3p4r2.build's own line for U4R0);
  
  the first 200 batches through mlog.LogPool (unchanged: md5 / float64 sum / shape / dtype of x and y) -> a step-log-format JSON (batches rows; losses empty: no training).
Compare with cmp: (258) 2 by ctl_check.batches (04631360, imported unchanged: md5 equal or sums within 1e-6) and JSON equality of the 200 rows.

       dv_stream.py cmp OUT.json A.json B.json [--json-equal]"""
import os, sys, json, time, argparse, hashlib, resource
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials'); os.environ.setdefault('PROXY_GB', '6')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
def cmp(out, fa, fb, json_equal):
    NX = 'LABS/first_painters/code/proxy4/next'; sys.path.insert(0, NX); md5f(f'{NX}/ctl_check.py') == '04631360aa62b08b796decf406040ab9' or sys.exit('ctl_check is not 04631360'); import ctl_check as K
    os.path.exists(out) and sys.exit(f'{out} exists'); LA, LB = json.load(open(fa)), json.load(open(fb)); n = min(200, len(LA['batches']), len(LB['batches'])); n == 200 or sys.exit(f'only {n} batches')
    ok, eq, worst = K.batches(LA, LB, 200); je = LA['batches'][:200] == LB['batches'][:200]; res = 'MATCH' if ok and (je or not json_equal) else 'DIFFER'
    R = dict(result=res, rule_258_2=bool(ok), md5_equal=eq, worst_rel_sum=worst, json_equal_rows=je, json_equal_required=json_equal, a=fa, a_md5=md5f(fa), b=fb, b_md5=md5f(fb), when=time.strftime('%F %T'))
    json.dump(R, open(out, 'w'), indent=1, default=str); print(res, {k: v for k, v in R.items() if k not in ('a', 'b')}, out, md5f(out))
def make(cell, dials, outd, jobs):
    import numpy as np, cv2, argparse as ap
    import dv_measure as DM; DR, dv = DM.DR, DM.dv; import mlog, train3p4n as N
    Z = DR.CELLS[cell]; S = DM.SIDES[Z['side']]; a = ap.Namespace(**DM.COM, kit=S['kit'], hosts=S['hosts'], cfile=S['cfile']); os.makedirs(outd, exist_ok=True)
    cg5, px, a2, run = DR.A.frozen(); DR.stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split)); D, dmd5 = DR.load_dials(dials, False, Z['side']); t = time.time()
    base = 'DVA1' if Z['side'] == 'A' else 'DVB4'; z, F, info = DR.build(a, px, a2, '0B', DM.SEED, sp, base, dict(dv.OFF)); sm = DR.M.ts('0B', DM.SEED)
    print(f'build {base} {time.time() - t:.0f} s; RSS {rss():.1f} GB', flush=True); real, paint = z.real, z.paint
    for jb in jobs:
        L, arm, h = jb.split(':'); L, h = int(L), int(h); f = f'{outd}/STREAM_{Z["side"]}_L{L}_{arm}_h{h}.steplog.json'
        if os.path.exists(f): print('exists', f); continue
        dv.install(paint, paint.ink_, px, DR.X15, dict(dv.OFF) if arm == 'OFF' else D)
        if L == 1: zz = z if base == 'DVA1' else DR.X15.MixB(real, paint, sm)
        else: zz = N.MixD(real, paint, sm, 8, 8, 8) if base == 'DVA1' else z
        zz.k = 0; src = DR.C.Ahead(zz, h, 19200) if h else zz; lp = mlog.LogPool(src, 200); t1 = time.time()
        for _ in range(200): lp.batch(None)
        if h:
            for q in src.P: q[0].terminate()
        json.dump(dict(arm=f'{cell}:{arm}', side=Z['side'], level=L, helpers=h, seed=DM.SEED, F_FE3=F, dials=(dv.OFF if arm == 'OFF' else D), dials_file=dmd5, off=arm == 'OFF', batches=lp.rows, losses=[], sec=time.time() - t1,
                       code=dict(dv_stream=md5f(os.path.abspath(__file__))) | DR.code(), note='batches only (no training); mlog.LogPool rows'), open(f + '.tmp', 'w'), default=float); os.replace(f + '.tmp', f)
        print(f'{os.path.basename(f)} {md5f(f)}: 200 batches, shape {lp.rows[0]["x_shape"]}; {time.time() - t1:.0f} s; RSS {rss():.1f} GB', flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'cmp':
        p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('out'); p.add_argument('a'); p.add_argument('b'); p.add_argument('--json-equal', action='store_true'); q = p.parse_args(); cmp(q.out, q.a, q.b, q.json_equal)
    else:
        p = argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('cell'); p.add_argument('dials'); p.add_argument('outd'); p.add_argument('jobs', nargs='+'); q = p.parse_args(); make(q.cell, q.dials, q.outd, q.jobs)
