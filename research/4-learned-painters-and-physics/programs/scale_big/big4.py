"""big4.py (lab scale-BIG): big2's reader with a mended grain step. big2 measures links 3 px far, cuts them off sharply and inverts the result in one go: some pattern sizes then look noiseless and the filter blows them up; a known stroke can vanish (stand-out 3.2 -> -1.2).
Here: links to 6 px, faded out in a straight line, then the 7 x 7 px filter that takes away what the neighbours foretell is solved for directly, at two strengths. Chosen from 24 filters on 4 kinds of made-up papyrus (t_filters.py): a stroke never stands out less than .98 of before, on long fibres up to 1.9 x"""
import torch, big2 as big, big3
R_, LAG = 3, 6; w = torch.arange(-R_, R_ + 1); dy, dx = [t.flatten() for t in torch.meshgrid(w, w, indexing='ij')]; DY, DX = dy[:, None] - dy, dx[:, None] - dx
class SafeDoor(big.Door):
    @torch.no_grad()
    def study(s, R):
        if not s.grain: return super().study(R)
        g, s.grain = s.grain, False; m, W, _ = super().study(R); s.grain = g; s.r = R_; G, K, L, h, wd = R.shape; Y = (W @ (R.transpose(1, 2).reshape(G, L, -1) - m)).view(G, L * K, h, wd); S = (h + 2 * LAG, wd + 2 * LAG); f = torch.fft.rfft2(Y, s=S); ac = torch.fft.irfft2((f.abs() ** 2).sum(1), s=S); d = torch.arange(-LAG, LAG + 1, device=R.device)
        p = 1 - d.abs() / (LAG + 1.); a = (ac[:, d][:, :, d] / ((h - d.abs())[:, None] * (wd - d.abs()) * L * K) * (p[:, None] * p)).to('cpu', torch.float64); n = 28; i = torch.arange(-LAG, LAG + 1) % n; T = torch.zeros(G, n, n, dtype=a.dtype); T[:, i[:, None], i] = a; T = torch.fft.irfft2(torch.fft.rfft2(T).real.clamp(min=0), s=(n, n)); A = T[:, DY % n, DX % n]; I = torch.eye(A.shape[-1], dtype=a.dtype); ks = []
        for fl in s.floor: k = torch.linalg.solve(A + fl * T[:, :1, :1] * I, I[len(I) // 2].expand(G, -1)[..., None]).view(G, 2 * R_ + 1, -1); k = k / k[:, R_, R_].view(-1, 1, 1); v = torch.einsum('ga,gab,gb->g', k.flatten(1), A, k.flatten(1)); ks.append((k.to(R.device, torch.float32), v.to(R.device, torch.float32)))          # v = the noise that is really left
        return m, W, ks
def mend(net): net.door.__class__ = SafeDoor; net.door.floor = (.1, .4) if net.door.grain else (); return net
class Big4(big.Big):
    def __init__(s, **kw): super().__init__(**kw); mend(s)
class Big43(big3.Big3):
    """with the scroll's own look as well"""
    def __init__(s, **kw): super().__init__(**kw); mend(s)
groups = big.groups; groups3 = big3.groups
if __name__ == '__main__':
    import wide; torch.set_num_threads(1); torch.manual_seed(0); g = torch.Generator().manual_seed(1); ok = []
    for kind in ('narrow', 'fibre', 'broad'):
        x, m, R = wide.world(12, 2, 10, g, kind); d = Big4(**big.SIZES['B_small']).door; D = d(R[:, 2:], R[:, :2]); K = d.K; s = [float(D[:, a:a + K].std()) for a in (0, K + 17, 2 * K + 17 + d.J * d.M)]; print(kind, 'spread of the read-outs on other bare crops (1 = right): plain, strong filter, soft filter', [round(v, 2) for v in s]); ok += [.8 < v < 1.3 for v in s]
    q = Big4(**big.SIZES['B_small']); z = q(x, R[:, :2]); z.sum().backward(); ok.append(z.shape == (12, 2, 16, 16)); n = Big4(**big.SIZES['B_small'], grain=False); ok.append(n.door.study(R[:, :2])[2] == [] and n(x, R[:, :2]).shape == z.shape); print('PASS' if all(ok) else 'FAIL', ok)
