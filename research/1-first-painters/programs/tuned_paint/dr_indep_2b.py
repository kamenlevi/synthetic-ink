"""DR2b (drand.py): independent check, no argus3. Split A, only crops from windows clean of DEV / TEST / reserve / proxy windows (DESIGN_CLEAN.json), blank 1 edited; compared with real (0) and blank 3. SEARCH numbers."""
import sys, time, json, zlib; sys.path.insert(0, 'LABS/TUNERS/code'); from common import *; import torch, feats as FE, dr2b_ingest as Q; from cues import cue_row, CN; from judge import fit_lr, bauc, auc, folds
torch.set_num_threads(4); O = f'{ROOT}/data/A'; rec = json.load(open(f'{O}/rec.json'))['rec']; sv = np.load(f'{O}/sv.npy', mmap_mode='r'); own = np.load(f'{O}/own.npy', mmap_mode='r'); ST = np.array([r['st'] for r in rec]); SG = np.array([r['seg'] for r in rec]); CLN = set(json.load(open(f'{ROOT}/data/DESIGN_CLEAN.json'))['clean']); KEEP = np.array([r['win'] in CLN for r in rec]); ST = np.where(KEEP, ST, 'touches DEV/TEST'); c = slice(48, 208); s = slice(24, 136); cr = slice(48, 112); A = ['real', 'b2', 'b3', 'ink', 'null']; S, C, RM = np.zeros((580, 5, 111), 'f'), np.zeros((580, 5, 6), 'f'), np.zeros((580, 5), 'f'); t0 = time.time()
for st in ('faint', 'mid', 'strong'):
    ix = np.nonzero(ST == st)[0]
    for k in range(0, len(ix), 8):
        j = ix[k:k + 8]; x = np.stack([np.array(sv[i]) for i in j])[..., c, c]; tv = np.stack([np.array(own[i]) for i in j])[..., c, c]; m = tv >= 128
        sd = [zlib.crc32(f'DR2b|{st}|{k}|{b}'.encode()) for b in range(len(x))]; PR = [(Q.syn(x[b, 1], m[b], sd[b], st), Q.null(x[b, 1], m[b], sd[b], st)) for b in range(len(x))]; G_ = dict(ink=np.stack([p[0] for p in PR]), null=np.stack([p[1] for p in PR])); assert (np.abs(G_['ink'].astype(int) - x[:, 1]) == np.abs(G_['null'].astype(int) - x[:, 1])).all()
        for a, V in enumerate([x[:, 0], x[:, 2], x[:, 3], G_['ink'], G_['null']]):
            S[j, a] = np.nan_to_num(FE.feats(torch.from_numpy(V[..., s, s].copy()), torch.from_numpy(m[:, s, s].copy())).numpy()); C[j, a] = [cue_row(v[:, cr, cr], q[cr, cr]) for v, q in zip(V, m)]; RM[j, a] = [np.sqrt(((v.astype(float) - y)[6:22][:, q] ** 2).mean()) for v, y, q in zip(V, x[:, 1], m)]
    print(st, round(time.time() - t0), flush=True)
np.savez(f'{ROOT}/data/dr2b_indep.npz', S=S, C=C, rms=RM); CP = json.load(open(f'{ROOT}/data/SPLIT_SURF.json'))['comps']; SG = np.array([CP[r['win']] for r in rec]); fo = folds(SG, 1)
def c2(a, b, q):
    f_ = fo[q]; x, y = S[q, a], S[q, b]; sa, sb = np.zeros(len(x)), np.zeros(len(x))
    for f in (0, 1): t = f_ != f; m = fit_lr(np.r_[x[t], y[t]], np.ones(2 * t.sum()), np.r_[np.ones(t.sum()), np.zeros(t.sum())], .1); sa[~t], sb[~t] = m(x[~t]), m(y[~t])
    return bauc(sa, sb, SG[q])
for st in ('faint', 'mid', 'strong'):
    q = ST == st; print(f'== {st} n={q.sum()} rms ink {np.median(RM[q, 3]):.1f} null {np.median(RM[q, 4]):.1f}')
    print('texture: real vs blank', c2(0, 2, q), '| real vs DR2b', c2(0, 3, q), '| real vs its null', c2(0, 4, q), '| DR2b vs blank', c2(3, 2, q), '| null vs blank', c2(4, 2, q), '| DR2b vs null', c2(3, 4, q), '| blank2 vs blank3', c2(1, 2, q))
    print('raw cue AUC vs real: DR2b', {n: round(float(auc(C[q, 3, k], C[q, 0, k])), 2) for k, n in enumerate(CN) if np.isfinite(C[q][:, (0, 3), k]).all()}, 'blank', {n: round(float(auc(C[q, 2, k], C[q, 0, k])), 2) for k, n in enumerate(CN) if np.isfinite(C[q][:, (0, 2), k]).all()})
