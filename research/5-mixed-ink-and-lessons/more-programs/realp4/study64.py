"""study64.py: lab scale-NET's door study (door_k2.py, md5 pinned, file untouched) with ONE sum in 64 bit: how the 17 layers of a crop hang together (lab scale128 07:26:41, the judge 07:29:33). Where papyrus is blanked all layers jump together and the last digits of a 32-bit sum decide.
on() swaps the function for every net made afterwards or before, in training and mapping. gap() = largest difference between card and processor, in chance of ink, on crops with a blanked strip."""
import os, sys, inspect, hashlib, contextlib
sys.path.insert(0, 'LABS/scale128/code'); import door_k2 as DA, torch
OLD, NEW = 'C = (X @ X.transpose(1, 2) / X.shape[2]).cpu().to(D);', 'Y = X.to(D); C = (Y @ Y.transpose(1, 2) / Y.shape[2]).cpu();'; study32 = DA.study
def on():
    if getattr(DA, 'SUM64', False): return
    s = open(DA.__file__).read(); hashlib.md5(s.encode()).hexdigest() == '965ef2d59625037767eef631569f12b9' or sys.exit('REFUSED: door_k2.py changed')
    i = s.index('@torch.no_grad()\ndef study('); f = s[i:s.index('\nclass Block', i)]; f.count(OLD) == 1 or sys.exit('REFUSED: the sum is not where it was'); exec(compile(f.replace(OLD, NEW), DA.__file__ + ':64', 'exec'), DA.__dict__); DA.SUM64 = True
def gap(n, out, x, dev):
    """x: finished crops (B,17,128,128) with blanks; the net as it maps: 32 bit, no half precision"""
    import copy; keep = torch.autocast; torch.autocast = lambda *a, **k: contextlib.nullcontext(); was = n.training
    try:
        with torch.no_grad(): a = torch.sigmoid(out(n.eval(), x.to(dev)).float()).cpu(); b = torch.sigmoid(out(copy.deepcopy(n).cpu().float().eval(), x.cpu()).float())
    finally: torch.autocast = keep; n.train(was)
    return float((a - b).abs().max())
def blanked(V, L, A, ready):
    """two crops of a batch, one with a hidden strip, one with a hidden corner, as masked papyrus looks (0 in all layers)"""
    V, L, A = (torch.from_numpy(q[[0, 8]].copy()) for q in (V, L, A)); V[0, :, :, :58] = 0; V[1, :, :40, 70:] = 0; return ready(V, L, A, torch)[0]
if __name__ == '__main__':
    torch.set_num_threads(1); g = torch.Generator().manual_seed(3); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t))
    x = torch.randn(4, 17, 128, 128, generator=g) * .6 + torch.randn(4, 1, 128, 128, generator=g); hole = x.clone(); hole[..., :58] = -6.; on(); on(); s64 = DA.study
    def exact(x): X = x.flatten(2).double(); X = X - X.mean(2, keepdim=True); C = X @ X.transpose(1, 2) / X.shape[2]; C = C + (.01 * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) + 1e-6) * torch.eye(17, dtype=torch.float64); return torch.linalg.solve_triangular(torch.linalg.cholesky(C), torch.eye(17, dtype=torch.float64).expand(4, -1, -1), upper=False)
    e = lambda f, x: float((f(x, (.005, .1))[1].double() - exact(x)).abs().max() / exact(x).abs().max()); r = [e(study32, x), e(s64, x), e(study32, hole), e(s64, hole)]; print('largest error of the layer matrix against all-64-bit: whole crops 32 / 64 bit %.1e %.1e, crops with a blank %.1e %.1e' % tuple(r))
    say('the swapped study is in use and its pieces keep their shapes', DA.study is s64 is not study32 and [t.shape for t in (*s64(x, (.1,))[:2], s64(x, (.1,))[2][0])] == [t.shape for t in (*study32(x, (.1,))[:2], study32(x, (.1,))[2][0])])
    say('with a blank the 64-bit sum is nearer the exact answer', r[3] < r[2] / 3); say('on whole crops both agree', abs(r[0] - r[1]) < 1e-4 and float((s64(x, (.1,))[0] - study32(x, (.1,))[0]).abs().max()) < 1e-2)
    m = DA.DoorAddon(w=32, depth=1); torch.nn.init.normal_(m.o.weight, 0, .1); say('gap() of a net against itself on one processor is 0, autocast comes back', gap(m, lambda n, x: n(x), hole, 'cpu') == 0 and torch.autocast.__name__ == 'autocast')
    import resource; print(f'{sum(ok)} of {len(ok)} PASS, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB'); sys.exit(0 if all(ok) else 1)
