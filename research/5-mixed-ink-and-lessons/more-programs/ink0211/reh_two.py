""""""
import sys, os, hashlib; H = 'LABS/ink0211'; sys.path.insert(0, H + '/code'); import reh
assert hashlib.md5(open(H + '/code/reh.py', 'rb').read()).hexdigest() == 'd9d302bf98120579bcda2fb68fb2f6dd', 'reh.py is another file'
reh.STARTS = (511, 512); say = lambda s: print(s.replace('WORD:', 'DESCRIPTION ONLY, two of three starts; the filed rule would have said:'))
v1, v2 = reh.verdict, reh.verdict2; reh.verdict = lambda T, seg: v1(T, seg, say); reh.verdict2 = lambda T, seg: v2(T, seg, say)
if __name__ == '__main__':
    if sys.argv[1] == 'read': reh.read(sys.argv[2])
    else:
        import tempfile
        with tempfile.TemporaryDirectory() as t: reh.dry(t)
