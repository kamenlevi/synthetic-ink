"""merge.py OUT.npz SHARD...: joins generator shards into one bank in dv.py's Nd format, streaming (never more than one shard in memory). Page numbers are shifted so that they stay unique; exact repeats are counted and refused."""
import sys, zipfile, hashlib, json, numpy as np
out, sh = sys.argv[1], sys.argv[2:]; Z = [np.load(f) for f in sh]; n = [len(z['meta']) for z in Z]; N = sum(n); seen = set(); meta, off = [], 0; w = {str(z['wear']) for z in Z}; assert len(w) == 1 and len({int(z['seed']) for z in Z}) == len(Z)
for z in Z: m = z['meta'].copy(); m[:, 0] += off; off += len(z['styles']); meta.append(m)
def put(f, name, shape, dtype, it):
    with f.open(name + '.npy', 'w', force_zip64=True) as h:
        np.lib.format.write_array_header_1_0(h, dict(descr=np.lib.format.dtype_to_descr(np.dtype(dtype)), fortran_order=False, shape=shape))
        for a in it: assert a.dtype == np.dtype(dtype); h.write(np.ascontiguousarray(a).tobytes())
def labs():
    for z in Z:
        a = z['lab']; b = np.packbits(a.reshape(len(a), -1), axis=1)
        for r in b: seen.add(hashlib.md5(r.tobytes()).digest())
        yield a
with zipfile.ZipFile(out, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as f:
    put(f, 'lab', (N, 160, 160), bool, labs()); put(f, 'M', (N, 3200), np.uint8, (z['M'] for z in Z)); put(f, 'meta', (N, 7), np.int64, meta)
    for k, v in dict(cols=Z[0]['cols'], letter=np.concatenate([z['letter'] for z in Z]), styles=np.concatenate([z['styles'] for z in Z]), wear=np.array(w.pop()), seeds=np.array([int(z['seed']) for z in Z])).items(): put(f, k, v.shape, v.dtype, [v])
print(N, 'outlines,', off, 'pages, exact repeats', N - len(seen), out, hashlib.md5(open(out, 'rb').read()).hexdigest()); assert len(seen) == N, 'exact repeats in the bank'
