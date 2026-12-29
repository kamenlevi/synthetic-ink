""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, torch, cv2, train3b as B
cg, px, a2, run = B.A.frozen(); B.add(px, a2); B.stem3.full_precision(); torch.set_num_threads(4); mk = lambda n, s: (torch.manual_seed(s), px.build_net(a2.NETS[n]))[1]
a, b = mk('HS', 131), mk('HB', 131); A_, B_ = a.state_dict(), b.state_dict(); ex = sorted(set(B_) - set(A_)); print('1. same start:', all(torch.equal(A_[k], B_[k]) for k in A_), '| new entries:', ex); assert all('running' in k or 'num_batches' in k for k in ex) and len(ex) == 6
g = np.random.default_rng(5); f = lambda s, h=512, w=512: np.clip(np.stack([cv2.GaussianBlur(np.random.default_rng([s, k]).normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2) for k in range(17)]) * 4, -4, 4)
for m in (a, b):          # a few training steps on noise, so that the learned values aren't at their start
    m.train(); o = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for k in range(12): x = torch.from_numpy(np.stack([f(100 * k + j, 128, 128) for j in range(4)]).astype(np.float32)); y = (x[:, 8] > .5).float(); l = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y); o.zero_grad(); l.backward(); o.step()
    m.eval()
def go(m, x):
    with torch.no_grad(): return torch.sigmoid(m(torch.from_numpy(x.astype(np.float32)[None])))[0].numpy()
X = f(1); Y = f(2) * 3 + 1.5; yy, xx = np.ogrid[:512, :512]
for r in (16, 32, 48, 56, 64, 96):
    far = np.maximum(abs(yy - 256), abs(xx - 256)) > r; Z = X.copy(); Z[:, far] = Y[:, far]; O = X.copy(); O[:, far] = 0; d = lambda m, q: abs(go(m, q)[256, 256] - go(m, X)[256, 256]); print(f"2. all papyrus farther than {r} px from the spot replaced / blanked: today's reader moves {d(a, Z):.5f} / {d(a, O):.5f}, repaired {d(b, Z):.7f} / {d(b, O):.7f}")
T = X[:, 96:416, 64:384]; s = (slice(64, 256),) * 2; print('3. same px in a 320 tile and in the 512 sheet, largest difference 64 px or more from the edge: today', f'{abs(go(a, T)[s] - go(a, X)[96:416, 64:384][s]).max():.5f}', 'repaired', f'{abs(go(b, T)[s] - go(b, X)[96:416, 64:384][s]).max():.7f}')
B2 = X.copy(); B2[:, :, :200] = 0; w = (slice(64, 448), slice(264, 448)); print('4. 39 % of the sheet blanked, spots 64 px or more from the blank: today', f'{abs(go(a, B2)[w] - go(a, X)[w]).max():.5f}', 'repaired', f'{abs(go(b, B2)[w] - go(b, X)[w]).max():.7f}')
