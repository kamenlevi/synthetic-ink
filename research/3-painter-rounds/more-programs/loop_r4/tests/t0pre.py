"""t0pre.py: go(P, side, k0, k1, names): does the driver's T0 bar call a sound candidate broken? Each candidate goes through the driver's own crop code (crops_loop.py 9a8d64a3, function paint) on SPENT draws, then T0's own number (letter px minus bare px of the same crop, all 17 layers). No reader, no real letter's score."""
import sys, os, json, hashlib, time, numpy as np; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CL = 'LABS/diverse_v3/v4/r1/code'
def go(P, side, k0, k1, names, dv, DM):
    hashlib.md5(open(CL + '/crops_loop.py', 'rb').read()).hexdigest().startswith('9a8d64a3') or sys.exit('crops_loop md5'); sys.path.insert(0, CL); import crops_loop as Q; half = {v: k for k, v in Q.SIDE.items()}[side]; c0 = P.comp
    def again(s_, f): J = json.load(open(f)); P.Don = dict(dv.OFF, **J['dials']); P.comp = dv.NEWID + np.arange(100000) if P.Don.get('Rp') else c0; return P
    DM.Painter = again
    for n in names:
        o = f'{H}/out/T0PRE_{n}_{side}.npz'; t = time.time(); os.path.exists(o) and os.remove(o); Q.paint(half, 'LOOP', f'{H}/VERSION_{n}.json', k0, k1, o); z = np.load(o, allow_pickle=False); X, K, B = z['X'], z['K'], z['bare']; ii = [i for i in range(len(X)) if B[i].sum() > 50]
        L = np.array([X[i][:, K[i]].mean(1) - X[i][:, B[i]].mean(1) for i in ii]); d = L.mean(1); se = d.std(ddof=1) / len(d) ** .5; print(f'T0PRE {side} {n}: {len(d)} crops, mean {d.mean():+.2f} grey, {d.mean() / se:.1f} standard errors ({"above" if d.mean() / se > 3 else "BELOW"} the bar of 3); by layer', L.mean(0).round(1).tolist(), f'{time.time() - t:.0f} s for {k1 - k0} draws', flush=True)
