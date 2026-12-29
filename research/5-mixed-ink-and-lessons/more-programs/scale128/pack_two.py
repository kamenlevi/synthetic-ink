"""pack_two.py (lab scale128): the proof maps in <home>/two (LOOK__*.npy, 152 windows of room, two windows filled, the rest NaN) kept without loss in a hundredth of the room.
  pack DIR      each LOOK__*.npy -> LOOK__*.two.npz (the filled windows, their places, the header, the md5 of the whole old file); the old file goes only when the file made again from the .npz ON DISK has the same md5
  back FILE     makes LOOK__*.npy again beside the .two.npz, checks its md5"""
import sys, os, io, glob, hashlib, numpy as np
def again(p):
    """the bytes of the old file, in pieces"""
    Z = np.load(p); sh = tuple(int(x) for x in Z['shape']); at = {int(i): k for k, i in enumerate(Z['at'])}; D = Z['data']; empty = np.full(sh[1:], np.nan, D.dtype); empty = Z['empty'] if 'empty' in Z else empty; yield Z['head'].tobytes()
    for i in range(sh[0]): yield (D[at[i]] if i in at else empty).tobytes()
def md5s(it):
    h = hashlib.md5()
    for b in it: h.update(b)
    return h.hexdigest()
def old(p): f = open(p, 'rb'); return iter(lambda: f.read(1 << 22), b'')
def pack(d):
    n = b0 = b1 = 0
    for f in sorted(glob.glob(f'{d}/LOOK__*.npy')):
        A = np.load(f, mmap_mode='r'); assert A.ndim == 3 and A.dtype == np.float16; at = [i for i in range(len(A)) if not np.isnan(np.asarray(A[i])).all()]; off = os.path.getsize(f) - A.nbytes; head = np.frombuffer(open(f, 'rb').read(off), np.uint8); hole = next(i for i in range(len(A)) if i not in at); m = md5s(old(f)); o = f[:-4] + '.two.npz'; s0 = os.path.getsize(f)
        np.savez_compressed(o, data=np.stack([np.asarray(A[i]) for i in at]), at=np.array(at), shape=np.array(A.shape), head=head, empty=np.asarray(A[hole]), md5=np.array(m)); del A
        if md5s(again(o)) != m: os.remove(o); sys.exit(f'{f}: not the same, left as it was')
        os.remove(f); n += 1; b0 += s0; b1 += os.path.getsize(o); print(os.path.basename(f), 'windows', at, m[:8], f'{s0 / 1e6:.0f} -> {os.path.getsize(o) / 1e6:.1f} MB', flush=True)
    open(f'{d}/PACKED.txt', 'w').write(f'22 Dec 2026, lab scale128: the LOOK__*.npy files here were packed without loss into LOOK__*.two.npz (each unpacked again and compared by md5 before the old one went).\nTo have one back: python scale128/code/pack_two.py back <file>.two.npz\n'); print(f'{n} files, {b0 / 1e9:.2f} -> {b1 / 1e9:.2f} GB')
def back(o):
    f = o[:-8] + '.npy'; assert o.endswith('.two.npz') and not os.path.exists(f)
    with open(f, 'wb') as q: [q.write(b) for b in again(o)]
    assert md5s(old(f)) == str(np.load(o)['md5']); print(f, 'is back, md5 as before')
if __name__ == '__main__': dict(pack=pack, back=back)[sys.argv[1]](sys.argv[2])
