"""the painter lab batch writer: config in -> labelled 0211 training pairs out (arm D / D2). Papyrus = real 0211 fold-X render crops; ink = gen.plant().
A version / config without a QC PASS record (R1 faint + mid PASS, R2 PASS, R3 PASS for this GEN_VERSION + config md5) cannot write a TRAINING
batch: the writer refuses. Exceptions: '--kind qc' (the fixed QC batch the gates read) and '--kind zero' is refused too unless QC passed (the D5
zero-amplitude control set is part of a training release).
Backgrounds: SPIRAL in_ef/render T<n>.zarr (array '0', 23 x H x W, layer 11 = surface), FOLD X ONLY via code/foldx.py's FOLDX.npz: the whole crop must
lie inside FOLDX[T] (ALLOW 984890ed & theta 0-180 & >= 2.5 mm from the split plane) and touch no LIST_070 / LIST_74c px (T<n>_x). Known places T15-T17
and null turns T12 / T14 / T19 / T23 are absent from FOLDX by construction (asserted). Unplanted 0211 px are UNLABELLED (ignore), never blank.
Column pitch: per crop, the median 3-D distance between horizontally adjacent px (from SPIRAL px X/Y/Z) -> x_scale = 1 / pitch for the stroke warp.
Output: LABS/first_painters/data/<GEN_VERSION>/<config md5>/<kind>/shard_<k>.npz with orig (n, 23, S, S) uint8, planted (n, 23, S, S) uint8,
  ink (n, S, S) bool = union of exact planted ink masks, label (n, S, S) uint8 = planted teacher field, meta json per crop; + MANIFEST.json.
"""
import sys, os, json, argparse, hashlib, zlib
import numpy as np, zarr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen
REND = 'DISK/prizes_renders/SPIRAL/ink/in_ef/render'; PX = 'DISK/prizes_renders/SPIRAL/ink/in_ef/px'
FOLDX = 'DISK/prizes_renders/the painter lab/geom/FOLDX.npz'; ROOT = 'DISK/prizes_renders/the painter lab'
DATA = 'LABS/first_painters/data'  # bulk shards on the Mac (the lead 14 Dec); QC records stay in ROOT
BAD_TURNS = {'T12', 'T14', 'T15', 'T16', 'T17', 'T19', 'T23'}
def qc_record(version, cmd5):
    p = f'{ROOT}/{version}/{cmd5}/QC_RECORD.json'
    if not os.path.exists(p): return None
    q = json.load(open(p)); return q if q.get('gen_version') == version and q.get('config_md5') == cmd5 else None
class Sampler:
    """Uniform over fold-X crop positions (weighted by turn area), whole crop inside FOLDX and away from excluded px."""
    def __init__(self, S, seed):
        F = np.load(FOLDX); self.S = S; self.turns = []; self.rng = np.random.default_rng(seed)
        for k in sorted(F.files):
            if k.endswith('_x') or k.endswith('_y'): continue
            assert k not in BAD_TURNS, k
            fx = F[k].astype(bool); ex = F[k + '_x'].astype(bool); bad = ~fx | ex
            ii = np.pad(bad.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            ok = (ii[S:, S:] - ii[:-S, S:] - ii[S:, :-S] + ii[:-S, :-S]) == 0          # crop with top-left (y, x) has no bad px
            ys, xs = np.nonzero(ok)
            if len(ys): self.turns.append((k, ys.astype(np.int32), xs.astype(np.int32)))
        w = np.array([len(t[1]) for t in self.turns], float); self.p = w / w.sum()
        self.info = {t[0]: int(len(t[1])) for t in self.turns}
    def draw(self):
        k, ys, xs = self.turns[self.rng.choice(len(self.turns), p=self.p)]; i = int(self.rng.integers(len(ys))); y0, x0 = int(ys[i]), int(xs[i]); S = self.S
        bg = np.asarray(zarr.open(f'{REND}/{k}.zarr', mode='r')['0'][:, y0:y0 + S, x0:x0 + S])
        P = np.stack([np.load(f'{PX}/{k}_{c}.npy', mmap_mode='r')[y0:y0 + S, x0:x0 + S] for c in 'XYZ']).astype(np.float64)
        step = np.linalg.norm(np.diff(P, axis=2), axis=0); pitch = float(np.median(step[np.isfinite(step)]))
        return k, y0, x0, bg, pitch
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--kind', required=True, choices=['qc', 'train', 'zero'])
    ap.add_argument('--n', type=int, required=True); ap.add_argument('--crop', type=int, default=256); ap.add_argument('--shard', type=int, default=64)
    ap.add_argument('--bank', default=f'{ROOT}/cbank/c1'); ap.add_argument('--sig', default='DISK/prizes_renders/READERWORK8/d1out/D1_SIGNATURE.json')
    a = ap.parse_args(); cfg = gen.cfg_full(json.load(open(a.config))); cmd5 = gen.cfg_md5(cfg); V = gen.GEN_VERSION
    assert cfg['surf_dst'] == 11, '0211 renders: surface layer 11'
    if a.kind in ('train', 'zero'):
        q = qc_record(V, cmd5)
        if not q or not (q.get('R1') == 'PASS' and q.get('R2') == 'PASS' and q.get('R3') == 'PASS'):
            sys.exit(f'REFUSED: no QC PASS record for {V} / {cmd5} (R1 faint+mid, R2, R3). A version that fails QC cannot ship training data.')
    sig = json.load(open(a.sig)) if os.path.exists(a.sig) else None; bank = gen.Bank(a.bank)
    seed = zlib.crc32(f"{cfg['seed']}|{a.kind}|{cmd5}".encode()); smp = Sampler(a.crop, seed); rng = np.random.default_rng(seed + 1)
    out = f'{DATA}/{V}/{cmd5}/{a.kind}'; os.makedirs(out, exist_ok=True)
    est_gb = a.n * (2 * 23 + 2) * a.crop ** 2 / 1e9; free = os.statvfs(DATA); free_gb = free.f_bavail * free.f_frsize / 1e9
    print(f'batch {V} {cmd5} {a.kind} n={a.n} crop={a.crop}: <= {est_gb:.2f} GB raw; Mac free {free_gb:.0f} GB', flush=True)
    assert free_gb - est_gb >= 60, 'Mac floor 60 GB'
    man = gen.manifest(cfg, a.sig, a.bank, dict(kind=a.kind, n=a.n, crop=a.crop, foldx_md5=gen.file_md5(FOLDX), sampler_turns=smp.info, seed=seed,
                                                 factory_md5=gen.file_md5(os.path.abspath(__file__))))
    json.dump(man, open(f'{out}/MANIFEST.json', 'w'), indent=1, default=float)
    buf = dict(orig=[], planted=[], ink=[], label=[], meta=[]); k = 0
    for i in range(a.n):
        T, y0, x0, bg, pitch = smp.draw(); c = dict(cfg, x_scale=1.0 / pitch)
        o, truth, units, masks = gen.plant(bg, np.ones(bg.shape[1:], bool), bank, c, rng, sig, zero_amp=(a.kind == 'zero'))
        ink = np.any(masks, 0) if masks else np.zeros(bg.shape[1:], bool)
        for kk, v in zip(('orig', 'planted', 'ink', 'label'), (bg, o, ink, truth)): buf[kk].append(v)
        buf['meta'].append(dict(turn=T, y0=y0, x0=x0, pitch=pitch, units=units))
        if len(buf['orig']) == a.shard or i == a.n - 1:
            np.savez_compressed(f'{out}/shard_{k:04d}.npz', **{kk: np.stack(buf[kk]) for kk in ('orig', 'planted', 'ink', 'label')},
                                meta=json.dumps(buf['meta'], default=float)); k += 1; buf = {kk: [] for kk in buf}
            print('shard', k, i + 1, flush=True)
    print('DONE', out)
if __name__ == '__main__': main()
