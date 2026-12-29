"""home_ok.py POD_OUT_FOLDER: exit 0 only if a machine's folder is home and whole: rc 0, and every file of the machine's own list there with its md5. Prints one line."""
import sys, os, hashlib
p = sys.argv[1]; f = f'{p}/OUT_MD5.txt'
if not (os.path.exists(f) and os.path.exists(f'{p}/RC') and os.path.exists(f'{p}/START.txt')): sys.exit(3)
rc = open(f'{p}/RC').read().strip(); bad = n = 0
for l in open(f):
    m, q = l.strip().split(None, 1); q = f"{p}/out/{q[2:] if q.startswith('./') else q}"; n += 1; h = hashlib.md5()
    if not os.path.exists(q): bad += 1; continue
    with open(q, 'rb') as g:
        for b in iter(lambda: g.read(1 << 22), b''): h.update(b)
    bad += h.hexdigest() != m
print(os.path.basename(p), 'rc', rc, 'files', n, 'missing or wrong', bad); sys.exit(0 if rc == '0' and not bad and n else 4)
