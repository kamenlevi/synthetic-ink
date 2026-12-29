"""lab why T2b: the PRE-REGISTERED report-only item of T2 that the first run did not print (PREREG_WHY.md line 28): 'how memory falls with the place's share of crops'.
Same readers, same crops, same code as T2 (imports t2_memory.py unchanged, md5-checked); saves per-crop memory / gain so the place analysis can be made, and checks that every
reader's mean memory equals T2.json's seed_memory (determinism). Per cell and arm: per place, mean memory (seeds averaged per crop) vs the place's share of the bank's crops;
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from why_common import Bank, auc, md5f, fmt, SCROLL
import t2_memory as T2M
T2_MD5 = '15d9748127a362a5bd86b57c514f0d64'


def main(a):
    import torch; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2)))
    H = os.path.dirname(os.path.abspath(__file__)); assert md5f(f'{H}/t2_memory.py') == T2_MD5, 't2_memory.py changed'
    ref = json.load(open(f'{H}/out/T2.json')); build = T2M.net_builder(); O = dict(code=md5f(__file__), t2_code=T2_MD5, cells={}, determinism={}); t0 = time.time(); per = {}
    for arm in a.arms.split(','):
        for c in SCROLL:
            B = Bank(c); idx = np.arange(B.n); Y = np.asarray(B.Y[idx]); pl = B.place[idx]; M0, MP = [], []
            for s in T2M.SEEDS[c]:
                nm = f'G4__{arm}__{c}__s{s}'; J = json.load(open(f'{T2M.RUNS}/{nm}.json')); w = f'{T2M.RUNS}/{nm}.pt'; assert md5f(w) == J['weights']
                m = build(); m.load_state_dict(torch.load(w, map_location='cpu', weights_only=True)); m.eval()
                z0 = T2M.run(m, B, B.X0, idx); zp = T2M.run(m, B, B.XH if arm == 'H' else B.XL, idx)
                M0.append([auc(z0[k], Y[k]) for k in range(len(idx))]); MP.append([auc(zp[k], Y[k]) for k in range(len(idx))])
                print(f'{time.time() - t0:6.0f}s {nm}: memory {np.nanmean(M0[-1]) - .5:+.4f}', flush=True)
            mem = np.nanmean(M0, 0) - .5; gain = np.nanmean(np.array(MP) - np.array(M0), 0); key = f'{arm}-{c}'
            seedmem = [float(np.nanmean(x) - .5) for x in M0]; refm = ref['cells'][key]['seed_memory']; O['determinism'][key] = dict(this=seedmem, T2=refm, max_abs_diff=float(np.max(np.abs(np.array(seedmem) - np.array(refm)))))
            places = sorted(set(pl)); share = np.array([np.mean(pl == p) for p in places]); pm = np.array([np.nanmean(mem[pl == p]) for p in places]); pg = np.array([np.nanmean(gain[pl == p]) for p in places])
            from scipy.stats import spearmanr
            rho = float(spearmanr(share, pm)[0]); rng = np.random.default_rng(7272); bs = []
            for _ in range(2000):
                k = rng.integers(0, len(places), len(places))
                if len(set(share[k])) > 2: bs.append(spearmanr(share[k], pm[k])[0])
            lo, hi = (np.nanpercentile(bs, [2.5, 97.5]) if len(bs) > 100 else (np.nan, np.nan)); top = share >= np.median(share)
            if top.all() or not top.any(): top = share > share.min() if (share > share.min()).any() else np.arange(len(share)) < len(share) // 2
            O['cells'][key] = dict(places=len(places), spearman_share_memory=[rho, float(lo), float(hi)], memory_bigger_half_of_places=float(np.average(pm[top], weights=share[top])),
                                   memory_smaller_half_of_places=float(np.average(pm[~top], weights=share[~top])), share_range=[float(share.min()), float(share.max())],
                                   per_place=[dict(place=str(p), share=float(s), memory=float(x), gain=float(g)) for p, s, x, g in zip(places, share, pm, pg)])
            per[key] = dict(mem=mem, gain=gain, place=np.asarray(pl, str))
            print(f"  {key}: places {len(places)}, share {share.min():.3f}..{share.max():.3f} | Spearman(place share, place memory) {rho:+.2f} [{lo:+.2f}, {hi:+.2f}] | memory in the bigger-share half of places "
                  f"{O['cells'][key]['memory_bigger_half_of_places']:+.3f} vs smaller-share half {O['cells'][key]['memory_smaller_half_of_places']:+.3f} | determinism max |diff| vs T2 {O['determinism'][key]['max_abs_diff']:.2e}", flush=True)
    json.dump(O, open(a.out, 'w'), indent=1); np.savez_compressed(a.out.replace('.json', '_percrop.npz'), **{f'{k}_{q}': v[q] for k, v in per.items() for q in v})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--arms', default='H,L'); main(p.parse_args())
