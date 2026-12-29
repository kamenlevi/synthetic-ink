"""mk_copyw_v4.py: copyw_v3.py 4b299511 -> copyw_v4.py, by exact replacements. New: pull=own | fast (memory form of the pull on the narrow filters, for this Mac's card only); the norm and the looks keep trainw.py's old form while the switches are off, so that lab grow's 62 tests run unchanged"""
import hashlib, os; H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/copyw_v3.py').read(); assert hashlib.md5(s.encode()).hexdigest() == '4b2995111b7f073ced3db191933f629f'
def r(a, b, n=1):
    global s; assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)
r("  fall=cos | root  ", "  pull=own | fast     fast: on the Mac's card the pull on flat filters of up to 192 channels is worked out with the channels lying last in memory: the same sum, three times as fast (wgrad.py, 23 Dec 19:16); nothing changes elsewhere\n  fall=cos | root  ")
r("fall='cos', aug=0,", "fall='cos', pull='own', aug=0,"); r("fall=str, aug=int", "fall=str, pull=str, aug=int")
r("F.silu(gn(up, a, b, f)).to(k.dtype)", "F.silu(gn(up, a, b, f) if f is not None else gn(up, a, b)).to(k.dtype)")
r("class Unit(torch.autograd.Function):", "PULL = ['own']; LAST = torch.channels_last\nclass Unit(torch.autograd.Function):")
a = "        gq, gk, go = torch.ops.aten.convolution_backward("; i = s.index(a); j = s.index("\n", i); line = s[i:j].strip()
s = s[:i] + '''        if PULL[0] == 'fast' and g.device.type == 'mps' and o is None and k.shape[-1] == 3 and k.shape[0] <= 192:
            e, z = g.flatten(0, 1), q.detach(); way = lambda e, z, k, m: torch.ops.aten.convolution_backward(e, z, k, None, [c.st] * 2, [p] * 2, [1, 1], False, [0, 0], 1, m); go = None
            gq = way(e, z, k, [True, False, False])[0] if c.needs_input_grad[0] or a is not None else None; gk = way(e.contiguous(memory_format=LAST), z.contiguous(memory_format=LAST), k.contiguous(memory_format=LAST), [False, True, False])[1].contiguous()
        else: ''' + line + s[j:]
r("        assert {k: tuple(S[k].shape) for k in S.keys()} in", "        PULL[0] = how['pull']; assert how['pull'] in ('own', 'fast'); assert {k: tuple(S[k].shape) for k in S.keys()} in")
r("rank=N.rank)); R.write()", "rank=getattr(N, 'rank', {}))); R.write()"); r("for k, v in N.rank.items()})", "for k, v in getattr(N, 'rank', {}).items()})")
open(f'{H}/copyw_v4.py', 'w').write(s); print('copyw_v4.py', hashlib.md5(s.encode()).hexdigest())
