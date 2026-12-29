"""fourx.py: how little of today's reader touches the depth layers, and what its first stage hands on. Counts only, made-up input."""
import sys; sys.path.insert(0, 'LABS/scale128/code'); import reader128 as R, ingestor as I, torch
m = R.Reader128(); st = R.size(m.net.stem); print('today: first stage', st, 'weights of', R.size(m), f'= {st/R.size(m):.2%}; it makes 8 features x 17 layers = 136 numbers a pixel and hands on 16')
for n, k in {'small (about today\'s work)': dict(ch=(48, 96, 144, 192), deep=1, bank=8), 'middle': dict(ch=(96, 192, 288, 384), deep=2, bank=16), '100M class': dict(ch=(96, 192, 384, 576), deep=2, bank=24)}.items():
    q = I.Ingest(**k); one = I.Ingest(**{**k, 'bank': 1}); t = [0]; h = [a.register_forward_hook(lambda a, i, o: t.__setitem__(0, t[0] + o.numel() * (a.weight[0].numel() if isinstance(a, torch.nn.Conv2d) else a.w.shape[2]))) for a in q.modules() if isinstance(a, (torch.nn.Conv2d, I.Mix))]
    with torch.no_grad(): q(torch.randn(2, 17, 64, 64), torch.randn(1, 2, 17, 64, 64))
    print(f'{n:28s} {R.size(q)/1e6:7.1f} M weights, {R.size(one)/1e6:5.1f} M at work on any one crop, {t[0]/2*4/1e9:6.2f} GMAC a 128 px crop (today 1.73)')
