"""lab scale 1a: what is inside a training batch at dose 1 / 4 / 8? No reader is loaded and nothing is scored. Builds DVA8's own batches (dv_run_v8.build, s511, CPU) at N batch numbers spread over the run and counts
"""
import argparse, json, os, resource, sys, time
F = 'LABS/first_painters/'; NX = f'{F}/code/proxy4/next'; P = f'{F}/data/teach/paris4'; LB = 'LABS/'
out, nb = sys.argv[1], int(sys.argv[2]); os.path.exists(out) and sys.exit('EXISTS'); sys.argv = sys.argv[:1]; sys.path.insert(0, NX); os.environ['DV_NEXT'] = NX
import dv_run_v8 as T, numpy as np
R2, A = T.R2, T.A; cg5, px, a2, run = A.frozen(); T.stem3.add(px, a2); import torch; torch.set_num_threads(2); T.stem3.full_precision(); T.cv2.setNumThreads(1); T.F0.m0_check()
a = argparse.Namespace(pack=f'{F}/data/cgen5/pack', split=f'{F}/data/proxy4/grounds/full255/SPLIT3.json', ink='DISK/prizes_renders/the painter lab/a3main', out='', kit=f'{P}/kits/kit_P4A', items=f'{P}/items', hosts=f'{LB}/p4mirror/big/HOSTS_P4M.npz', cfile=f'{LB}/p4mirror/out/C_PUBF_M.json', r10=None, steps=19200, device='cpu', helpers=0, dry=False)
D, dm = T.load_dials(f'{NX}/DIALS_A_c2off.json', False, 'A'); assert dm == 'b469c5abc7c577083c1fed5d83afa273'
z, Fe, info = T.build(a, px, a2, '0B', 511, json.load(open(a.split)), 'DVA8', D); print('built', info['layout'], flush=True)
rp = z.real; J = dict(n=nb, class_components=info['dv']['class_components'], real_letters_per_bin=[len(q) for q in rp.ink], CMIX=[float(v) for v in px.CMIX], params=int(sum(p.numel() for p in px.build_net(a2.NETS[T.X.NET]).parameters())), net=T.X.NET, rows=[])
ks = np.linspace(0, 19199, nb).astype(int); t = time.time()
for k in ks:
    X, Y = z.at(int(k)); J['rows'].append(dict(k=int(k), ink=(Y == 1).sum((1, 2)).tolist(), zero=(Y == 0).sum((1, 2)).tolist())); len(J['rows']) % 10 == 0 and print(len(J['rows']), round(time.time() - t), 's', flush=True)
I, Z = np.array([r['ink'] for r in J['rows']], float), np.array([r['zero'] for r in J['rows']], float)
for d, (b, p) in {'1': (4, 2), '4': (8, 8), '8': (13, 16)}.items():
    re, bl, pa = slice(0, 8), slice(8, 8 + b), slice(21, 21 + 2 * p); ink = I[:, re].sum(1) + I[:, pa].sum(1); ze = Z[:, re].sum(1) + Z[:, bl].sum(1) + Z[:, pa].sum(1)
    # the loss is .5 x mean over the batch's ink px + .5 x mean over its label-0 px, so a group's weight in the loss is its share of each pool, averaged over batches
    J[f'dose{d}'] = dict(crops=8 + b + 2 * p, crop_share=dict(real=8 / (8 + b + 2 * p), blank=b / (8 + b + 2 * p), painted=2 * p / (8 + b + 2 * p)), ink_weight=dict(real=float((I[:, re].sum(1) / ink).mean()), painted=float((I[:, pa].sum(1) / ink).mean())),
        zero_weight=dict(real_crops=float((Z[:, re].sum(1) / ze).mean()), blank_crops=float((Z[:, bl].sum(1) / ze).mean()), painted_crops=float((Z[:, pa].sum(1) / ze).mean())), ink_px=float(ink.mean()), zero_px=float(ze.mean()))
    print('dose', d, J[f'dose{d}'], flush=True)
J['peak_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9; json.dump(J, open(out, 'w'), indent=1); print('real letters per bin', J['real_letters_per_bin'], 'params', J['params'], 'peak GB', J['peak_gb'])
