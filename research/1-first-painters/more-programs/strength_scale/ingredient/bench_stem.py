"""lab ingredient speed check (label-free): fixin.stem_map one version at a time vs a batched copy of the same arithmetic, on a
176 px region of one 1B own-training 0814 window, plus the 2D body on 288 px crops single vs batched. Prints times and max |d|."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor')
import numpy as np
import yard_cause as YC
FI, A, T3 = YC.FI, YC.A, YC.T3
import torch, torch.nn.functional as F
T = 'LABS/first_painters/data/teach'; PACK = 'LABS/first_painters/data/cgen5/pack'
def stem_batch(net, X, S):
    """fixin.stem_map for X (N,1,17,H,W) in one pass (no blocks; regions here are small): same ops, batch N"""
    f = net.stem.features
    with torch.no_grad():
        h = F.leaky_relu(FI._in(f[3](F.leaky_relu(FI._in(f[0](X), *S[0], f[1]), .01)), *S[1], f[4]), .01)
        w = torch.softmax(net.stem.attention_logits(h).float(), 2); return torch.cat([(h * w.to(h.dtype)).sum(2), h.amax(2)], 1)
def main():
    torch.set_num_threads(4)
    cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); T3.stem3.full_precision()
    nm = 'T3__RP__1B__s131'; h = json.load(open(f'{T}/RP_SEAL.json'))['weights'][nm]; assert A.md5f(f'{T}/rp_set/{nm}.pt') == h
    win = 'a8_0814_PLACE_W01'; D = A.Data(PACK, 1, names=[win]); V = np.asarray(D.V(win)); st = px.norm_stats(D, [win], {})[0]
    m = px.build_net(a2.NETS[T3.NET]); m.load_state_dict(torch.load(f'{T}/rp_set/{nm}.pt', map_location='cpu', weights_only=True)); m = m.eval()
    X0 = FI.prep(V[:, 300:476, 300:476], st); S = FI.stats(m, X0)      # statistics of this region only: a speed test, not a score
    rng = np.random.default_rng(3); N = 12
    Xs = [X0 + torch.from_numpy(rng.normal(0, .05, X0.shape).astype(np.float32)) for _ in range(N)]
    t = time.time(); one = [FI.stem_map(m, x, S) for x in Xs]; t1 = time.time() - t
    t = time.time(); bat = stem_batch(m, torch.cat(Xs, 0), S); t2 = time.time() - t
    d = max(float((bat[i:i + 1] - one[i]).abs().max()) for i in range(N))
    G = torch.cat(one, 0); Gc = F.pad(G, (56, 56, 56, 56), mode='replicate')   # 288 px crops
    with torch.no_grad():
        t = time.time(); b1 = [torch.sigmoid(m.body(Gc[i:i + 1])) for i in range(N)]; t3 = time.time() - t
        t = time.time(); b2 = torch.sigmoid(m.body(Gc)); t4 = time.time() - t
    d2 = max(float((b2[i:i + 1] - b1[i]).abs().max()) for i in range(N))
    print(json.dumps(dict(region=176, N=N, stem_single_s=round(t1 / N, 3), stem_batched_s=round(t2 / N, 3), stem_maxdiff=d, body288_single_s=round(t3 / N, 3), body288_batched_s=round(t4 / N, 3), body_maxdiff=d2)))
if __name__ == '__main__': main()
