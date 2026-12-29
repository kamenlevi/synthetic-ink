"""loop/ft/cloud/pngsv.py pack SV.npy OUT.bin PROCS | unpack IN.bin SV.npy MD5 PROCS: a scan file (n, 17, 1024, 1024) of whole numbers as lossless PNG pictures, one a layer (about .53 of the size), and back. unpack ends with an error unless the rebuilt .npy file has the Mac file's md5."""
import sys, os, json, struct, hashlib, numpy as np
from multiprocessing import get_context
def enc(a):
    import cv2; cv2.setNumThreads(1); f, i = a; x = np.load(f, mmap_mode='r')[i]; return [cv2.imencode('.png', np.ascontiguousarray(q), [cv2.IMWRITE_PNG_STRATEGY, 2, cv2.IMWRITE_PNG_FILTER, 128])[1].tobytes() for q in x]
def dec(a):
    import cv2; cv2.setNumThreads(1); src, out, i, L = a; m = np.load(out, mmap_mode='r+')
    with open(src, 'rb') as f:
        for l, (o, n) in enumerate(L): f.seek(o); q = cv2.imdecode(np.frombuffer(f.read(n), np.uint8), cv2.IMREAD_UNCHANGED); assert q.shape == m.shape[2:] and q.dtype == np.uint8; m[i, l] = q
    m.flush(); return i
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def pack(src, out, k):
    x = np.load(src, mmap_mode='r'); assert x.dtype == np.uint8 and x.ndim == 4; L = []
    with open(out + '.tmp', 'wb') as f, get_context('spawn').Pool(int(k)) as p:
        f.write(b'\0' * 16)
        for w in p.imap(enc, [(src, i) for i in range(len(x))], 1):
            r = []
            for b in w: r.append((f.tell(), len(b))); f.write(b)
            L.append(r)
        o = f.tell(); j = json.dumps(dict(shape=x.shape, index=L, md5=md5(src))).encode(); f.write(j); f.seek(0); f.write(struct.pack('<QQ', o, len(j)))
    os.replace(out + '.tmp', out); print('PACKED', src, f'{os.path.getsize(out) / os.path.getsize(src):.3f} of the size', os.path.getsize(out), md5(out), flush=True)
def unpack(src, out, want, k):
    with open(src, 'rb') as f: o, n = struct.unpack('<QQ', f.read(16)); f.seek(o); J = json.loads(f.read(n))
    J['md5'] == want or sys.exit('REFUSED: the pack was made from another file'); m = np.lib.format.open_memmap(out, 'w+', np.uint8, tuple(J['shape'])); m.flush(); del m
    with get_context('spawn').Pool(int(k)) as p: [None for _ in p.imap_unordered(dec, [(src, out, i, L) for i, L in enumerate(J['index'])], 1)]
    md5(out) == want or sys.exit('REFUSED: the rebuilt file differs from the Mac file'); print('UNPACKED', out, 'equal to the Mac file', flush=True)
if __name__ == '__main__': dict(pack=pack, unpack=unpack)[sys.argv[1]](*sys.argv[2:])
