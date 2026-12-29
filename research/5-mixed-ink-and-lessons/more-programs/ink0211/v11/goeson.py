"""goeson.py (lab ink0211): a net that starts from finished weights, for lab argusft's trainer (NET=.../goeson.py). Everything but net() is the base net's own file.
  BASE_NET  file of the net (lector/code/lector1.py, scale128/atra/v9b.py) | BASE_PT  its saved reader (the running mean) | BASE_MD5  md5 of BASE_PT; another file is refused
net(seed) gives the finished weights whatever the seed; every name must fit, both ways.      goeson.py test"""
import os, sys, hashlib, importlib.util as iu, torch
E = os.environ.get; _md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def _lib(f): sys.path.insert(0, os.path.dirname(f)); p = iu.spec_from_file_location('basenet', f); m = iu.module_from_spec(p); sys.modules['basenet'] = m; p.loader.exec_module(m); return m
def _start(g):
    f, w, h = E('BASE_NET'), E('BASE_PT'), E('BASE_MD5'); assert f and w and h, 'BASE_NET, BASE_PT and BASE_MD5 are needed'; assert _md5(w) == h, 'BASE_PT is another file'; m = _lib(f); q = torch.load(w, map_location='cpu', weights_only=True); q = q.get('mean', q); g.update({k: v for k, v in vars(m).items() if not k.startswith('__') and k != 'net'})
    def net(seed=511): n = m.net(seed); n.load_state_dict(q, strict=True); assert all(bool(torch.isfinite(p).all()) for p in n.parameters()); return n
    g['net'] = net; g['BASE'] = dict(net=f, net_md5=_md5(f), weights=w, weights_md5=h)
def test():
    import tempfile; ok = []; tell = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); LB = 'LABS/'; torch.set_num_threads(1)
    for f in (f'{LB}/lector/code/lector1.py', f'{LB}/scale128/atra/v9b.py'):
        with tempfile.TemporaryDirectory() as t:
            m = _lib(f); a = m.net(5)
            with torch.no_grad(): [p.add_(.01 * torch.randn_like(p)) for p in a.parameters()]
            w = f'{t}/a.pt'; torch.save(a.state_dict(), w); os.environ.update(BASE_NET=f, BASE_PT=w, BASE_MD5=_md5(w)); g = {}; _start(g); b = g['net'](511); x = torch.randn(1, 17, 64, 64)
            with torch.no_grad(): tell(f'{os.path.basename(f)}: the same answers as the saved net, others than a fresh one', torch.equal(m.answer(a.eval(), x), g['answer'](b.eval(), x)) and not torch.equal(m.answer(m.net(511).eval(), x), g['answer'](b, x)))
            os.environ['BASE_MD5'] = '0'
            try: _start({}); bad = False
            except AssertionError: bad = True
            tell('another file is refused', bad); torch.save({k: v for k, v in list(a.state_dict().items())[1:]}, w); os.environ['BASE_MD5'] = _md5(w); g = {}; _start(g)
            try: g['net'](); bad = False
            except RuntimeError: bad = True
            tell('a missing weight is refused', bad)
    print(sum(ok), 'of', len(ok)); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': test()
else: _start(globals())
