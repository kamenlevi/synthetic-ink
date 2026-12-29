"""lab ink0211 r0211f.py: r0211d.py (version 2b: moved real 0139 ink on 0211-like papyrus, straight labels) with ONE change: the training starts from RALLP_S 511-513 (lab scale128's REAL1S: 2,216 real letters of 0139, 0814 and Paris 4, straight labels) instead of PUB 511-513 (54 windows, crooked labels).
Why: PUB's first 3D part learned with labels 9 px beside the ink and stays frozen in this trainer, so 2b can't repair it. Batches, arms, draws, loss, steps: r0211d.py's, unchanged, so a stream made by r0211d.py serves both.
r0211f.py check | train START K DEV OUT (ARMS, STREAM as in r0211d.py)"""
import os, sys, json; H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import r0211d as D; Q, S = D.Z.Q, D.S
assert S.md5f(D.__file__) == '7f777337aba1a619e5e75cf80e922865'; P = 'LABS/first_painters/data/pod_out/c1222-real1s/out/out/T3__RALLP_S__0B__s{0}'; W = {511: '1a80b0ed', 512: 'aa1fbce4', 513: '291bc4d4'}          # the md5s lab scale128 posted with its checks, 07:34:09
def reader(bb, px, a2, torch):
    f = P.format(bb); m = S.md5f(f + '.pt'); j = json.load(open(f + '.json')); assert m[:8] == W[bb] and m == j['weights'] and j['arm'] == 'RALLP_S' and j['seed'] == bb and j['net'] == 'HS', f'RALLP_S {bb} is not the read one'
    n = px.build_net(a2.NETS['HS']); n.load_state_dict(torch.load(f + '.pt', map_location='cpu', weights_only=True)); return n.eval()
old = Q.reader
def check():
    R2, px, a2, torch = Q.frozen(); x = torch.from_numpy(__import__('numpy').random.default_rng(0).normal(0, 1, (2, 17, 128, 128)).astype('float32'))
    for bb in W:
        a, b = old(bb, px, a2, torch), reader(bb, px, a2, torch); A, B = a.state_dict(), b.state_dict(); assert list(A) == list(B) and all(A[k].shape == B[k].shape for k in A)
        with torch.no_grad(): u, v = a(x), b(x)
        assert torch.isfinite(v).all() and not torch.equal(u, v); print(bb, 'same net, other weights; answers on noise finite', tuple(v.shape))
    print('CHECK OK')
def train(seed, K, DEV, out):
    assert 'r0211f' in os.path.basename(out.rstrip('/')), 'own folder only'; Q.reader = reader; D.train(seed, K, DEV, out)
    for a in D.B.ARMS: f = f'{out}/{a}_p{seed}.json'; j = json.load(open(f)); j.update(start_reader='RALLP_S', start_weights=S.md5f(P.format(int(seed)) + '.pt'), start_code=S.md5f(os.path.abspath(__file__))); json.dump(j, open(f, 'w'), indent=1)
if __name__ == '__main__': {'check': check, 'train': train}[sys.argv[1]](*sys.argv[2:])
