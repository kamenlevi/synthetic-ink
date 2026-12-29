""""""
import io, json, os, sys, zipfile; import numpy as np
OFF = dict(level=.0332, more=.0307); CTX = dict(level=.0328, more=.0268)      # OFFICIAL (the checker 00:33): 1.25 x the bootstrap SE of the OC's made-up runs (ocse.py, OC3D_SE.json), the same quantity flags3 prints | context only: 1.25 x the OC's scatter
OC = [97, 99, 41]; CUTS = (208.0, 226.0); TAG = "noise above the OC's assumption"; REC = dict(per_try='twins / half alike: ideal passes 83 / 78 %, broken 2 / 7 %, reads but no use of more ink 5 / 17 %', both_tries='(37b): the two tries share the 33 windows, so their errors go together (correlation ~.8 to .96): broken passes either 3.2-2.5 / 10.3-8.5 %, no use of more ink 7.5-6.2 / 23.4-19.9 %, an ideal reader is stopped by both 10.6-14.1 / 14.5-18.7 %')
LEN = dict(d='first try, 19,200 steps, training loss not flat; a fail means: not shown at the resolution of 3d at 19,200 steps', d2='the one fallback, 38,400 steps, not flat at 38,400, length chosen from training loss only; a fail means: not shown at the resolution of 3d at 19,200 or 38,400 steps')
FP32 = dict(cudnn_tf32=False, matmul_tf32=False, autocast=False, params=['torch.float32'])
def main(step, d):
    p = json.load(open(f'{d}/FLAGS_{step}.json'))['result']['pooled']; o = {}
    for k, q in (('level', 'se_level'), ('more', 'se_more')): o[k] = dict(se=p[q], limit=OFF[k], tag=TAG if p[q] > OFF[k] else 'ok', context_limit=CTX[k], above_context_limit=bool(p[q] > CTX[k]))
    C = set(); Q = {}
    for f in sorted(x for x in os.listdir(d) if x.startswith(f'{step}__') and x.endswith('.zip')):
        with zipfile.ZipFile(f'{d}/{f}') as z, np.load(io.BytesIO(z.read(f[:-4] + '.npz'))) as r: t = r['u_tmed']; Q[f[len(step) + 2:-4]] = json.loads(str(r['meta'])).get('precision') if 'meta' in r.files else None; C.add((len(r['wins']), *np.bincount((t >= CUTS[0]).astype(int) + (t >= CUTS[1]), minlength=3).tolist()))
    o['letters'] = dict(windows_faint_mid_strong=sorted(C), as_in_OC=C == {(33, *OC)}); o['precision'] = dict(runs=len(Q), all_fp32_tf32_off=bool(Q) and all(q == FP32 for q in Q.values()), record=FP32, matching=[k for k, q in Q.items() if q == FP32], NOT_matching={k: q for k, q in Q.items() if q != FP32}); o['record'] = REC; o['length'] = LEN[step]; json.dump(o, open(f'{d}/AUDIT_{step}.json', 'w'), indent=1); print('(37a) EXTRAS:', o); return o
if __name__ == '__main__': main(*sys.argv[1:3])
