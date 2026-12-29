"""lab fine hostcheck.py: do DVA4's painted crops and the unpainted hosts agree exactly far outside the outline, in all 17 layers?"""
import numpy as np, sys, cv2; s = sys.argv[1]
z = np.load(f'LABS/loop_r4/out/T0PRE_r4parent_{s}.npz'); print(s, {k: z[k].shape for k in z.files if z[k].ndim > 1}); X = z['X']; H = np.load(f'LABS/fine/big/HOST_{s}.npz')['H']; K = z['K'].astype(bool)
bad = 0; px = 0; inn = 0; lay = np.zeros(17, int); mx = 0
for x, h, k, o in zip(X, H, K, z['other'].astype(bool)):
    d = cv2.distanceTransform((~(k | o)).astype(np.uint8), cv2.DIST_L2, 5); far = d > 12; q = x != h; px += far.sum() * 17; b = q[:, far].sum(); bad += b; mx = max(mx, int(b)); lay += q.any((1, 2)); inn += q[:, k].any()
print(s, 'letters', len(X), 'px compared outside 12 px', px, 'different', bad, 'worst letter', mx, '| letters with paint inside', inn, '| letters changed per layer', lay.tolist())
