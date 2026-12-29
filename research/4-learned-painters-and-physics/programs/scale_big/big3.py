"""big3.py (lab scale-BIG): big2's reader + THE SCROLL'S OWN INK LOOK, measured while reading. In big2 the memory slots gave nothing (their gain is 0.000 so far), so the step is written out instead of hoped for:
  1 a small scout (two convolution layers on the door's read-outs) gives a first rough ink map of every crop
  2 over ALL crops of the scroll at once: mean read-out where the scout sees ink, minus where it sees bare papyrus = what ink looks like HERE (depth profile, fine pattern, each in the door's units)
  3 that look is laid back over every px (a matched filter made for this scroll), one new input map a group of read-outs, plus how clear the look is; the big body reads once, with these maps
The more crops of a scroll are read together, the better the look is known; no labels are used. At the start the scout knows nothing, the look is zero and the net equals big2."""
import torch, torch.nn as nn, torch.nn.functional as F, big2 as big
class Big3(big.Big):
    def __init__(s, sw=24, rounds=1, **kw):
        super().__init__(**kw); d = s.door; e = [d.J * d.M] if d.J else []; s.gr = [d.K, d.look.shape[1]] + ([d.K] + e) * len(d.floor) + (e if not d.floor else []); s.C = sum(s.gr); assert s.C + d.K == d.out; n = s.inp.in_channels; s.rounds = rounds
        s.sc = nn.Sequential(nn.Conv2d(n, sw, 3, padding=1), big.Res(sw), big.Res(sw)); s.so = nn.Conv2d(sw, 1, 1); nn.init.zeros_(s.so.weight); nn.init.zeros_(s.so.bias); s.gain = nn.Parameter(torch.ones(s.C)); s.sc2 = nn.Conv2d(2 * len(s.gr), 1, 1); nn.init.zeros_(s.sc2.weight); nn.init.zeros_(s.sc2.bias); s.inp = nn.Conv2d(n + 2 * len(s.gr), s.inp.out_channels, 3, padding=1)
    def own_look(s, a, z, G):
        """a (G*n,C+,H,W) read-outs, z (G*n,1,H,W) rough map -> (G*n, 2 x groups, H, W)"""
        A = a[:, :s.C].float(); p = torch.sigmoid(z.float()); r = 1 - p; m = lambda w: (A * w).sum((2, 3)).view(G, -1, s.C).sum(1) / (w.sum((1, 2, 3)).view(G, -1).sum(1)[:, None] + 8.); D = (m(p) - m(r)) * s.gain; n = len(a) // G; o = []
        for x, d in zip(A.split(s.gr, 1), D.split(s.gr, 1)): q = (d.pow(2).sum(1) + 1e-4).sqrt(); t = ((d / q[:, None]).repeat_interleave(n, 0)[..., None, None] * x).sum(1, keepdim=True); k = (q * 4).repeat_interleave(n, 0).view(-1, 1, 1, 1); o += [t * k.clamp(max=1), k.clamp(max=4).expand_as(t)]
        return torch.cat(o, 1)
    def forward(s, x, refs=None):
        G, n, L, H, W = x.shape; a = s.door(x, refs); w = s.door.study((refs if s.door.refs else x).float())[1].detach(); w = w / w.flatten(1).norm(dim=1).view(-1, 1, 1) * 4; t = s.tok.expand(G, -1, -1) + s.code(w.flatten(1))[:, None]; z = s.so(s.sc(a))
        for _ in range(s.rounds): u = s.own_look(a, z, G); z = z + s.sc2(u)
        y, t = s.body(torch.cat([a, u], 1), G, t); return (y + z).view(G, n, H, W)
def groups(net, kw, lr=2e-3, wd=.02):
    new = [p for n, p in net.named_parameters() if n.split('.')[0] in ('sc', 'so', 'sc2', 'gain', 'inp')]; ids = {id(p) for p in new}
    class Old:          # big2's rates for everything big2 has
        named_parameters = staticmethod(lambda: [(n, p) for n, p in net.named_parameters() if id(p) not in ids])
    return big.groups(Old, {k: v for k, v in kw.items() if k not in ('sw', 'rounds')}, lr, wd) + [dict(params=[p for p in new if p.dim() >= 2], lr=lr, base=lr, weight_decay=wd), dict(params=[p for p in new if p.dim() < 2], lr=lr, base=lr, weight_decay=0.)]
if __name__ == '__main__':
    import fw; torch.set_num_threads(1); torch.manual_seed(0); g = torch.Generator().manual_seed(1); kw = big.SIZES['B_small']; q = Big3(**kw); x, m, r, _, _ = fw.world(3, 4, 2, g); z = q(x, r); print(big.size(q) / 1e6, 'M', tuple(z.shape), 'zero at the start:', float(z.detach().abs().max()) == 0); print('every weight has a rate once:', sum(p.numel() for d in groups(q, kw) for p in d['params']) == big.size(q))
    # with the TRUE map as the rough map, is the look found? compare with the true ink profile
    a = q.door(x, r).detach(); t = m.view(12, 1, 16, 16) * 12 - 6; u = q.own_look(a, t, 3); k = u[:, 2:3]; on = m.view(12, 1, 16, 16) > .5; print('own look, layers: mean on ink / bare', round(float(k[on].mean()), 2), round(float(k[~on].mean()), 2)); [nn.init.normal_(l.weight, 0, .1) for l in (q.so, q.o, q.sc2)]; z = q(x, r); x2 = x.clone(); x2[1, 0] += 1; d = (q(x2, r) - z).detach().abs().amax((2, 3)) > 0; print('one crop of scroll 2 moves', d.tolist())
