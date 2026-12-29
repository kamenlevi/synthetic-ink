"""the checker 16:25 / the lead 16:35 diagnosis, readers unchanged: for ONE weight (MB s511) and every window of the 932 letters, per run:
 md5 of the window's voxels (P.sv[w]) against the pack MANIFEST's md5_sv17, md5 of pap / t, md5 of the norm stats, md5 of the weight file and of its state on the device read back,
 and md5 of the SINGLE map from px.infer, computed TWICE in this run (in-run repeat). Writes OUT.json; compare two runs with --compare A.json B.json. Prints only md5 agreement counts, never a score.
"""
import sys, os, json, hashlib, argparse, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
h = lambda b: hashlib.md5(b).hexdigest()
if sys.argv[1] == '--compare':
    A, B = (json.load(open(x)) for x in sys.argv[2:4])
    for k in ('sv', 'sv_manifest_ok', 'pap', 't', 'st', 'map1', 'map2'):
        same = sum(A['win'][w][k] == B['win'][w][k] for w in A['win']); print(f'{k}: equal between runs in {same} of {len(A["win"])} windows')
    print('in-run repeat equal: run A', sum(v['map1'] == v['map2'] for v in A['win'].values()), '| run B', sum(v['map1'] == v['map2'] for v in B['win'].values()), 'of', len(A['win']))
    print('weight file / device state equal:', A['wfile'] == B['wfile'], A['wdev'] == B['wdev']); sys.exit()
import read_mix as R, torch, cv2
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'out')]; p.add_argument('--device', default='mps'); p.add_argument('--go'); a = p.parse_args()
P, L, C = R.letters(a.pack, a.split, a.shares, False); ws = sorted({e['w'] for e in L}); man = {q['win']: q for q in json.load(open(f'{a.pack}/MANIFEST_V5.json'))['windows']}
torch.set_num_threads(3); cv2.setNumThreads(1); cg, px, a2, run = R.A.frozen(); R.T3.stem3.add(px, a2); R.T3.stem3.full_precision()
Z = json.load(open(a.seal)); n = 'T3__MB__0B__s511'; r = R.find(a.roots, n); wf = R.md5(f'{r}/{n}.pt'); wf == Z['weights'][n] or sys.exit('weight differs from the seal')
m = px.build_net(a2.NETS['HS']); m.load_state_dict(torch.load(f'{r}/{n}.pt', map_location='cpu')); m = m.to(a.device).eval(); wd = h(b''.join(v.detach().cpu().numpy().tobytes() for v in m.state_dict().values()))
out = dict(letters=C['used'], wfile=wf, wdev=wd, device=a.device, torch=torch.__version__, win={}); t0 = time.time()
for w in ws:
    nm = P.names[w]; x = np.asarray(P.sv[w]); st = px.norm_stats(type('D', (), dict(V=staticmethod(lambda q: P.sv[w]), P=staticmethod(lambda q: P.pap[w]))), [nm], {})[0]
    m1 = px.infer(m, x, st, a.device); m2 = px.infer(m, x, st, a.device)
    out['win'][str(w)] = dict(name=nm, sv=h(x.tobytes()), sv_manifest_ok=h(x.tobytes()) == man[nm].get('md5_sv17'), pap=h(np.asarray(P.pap[w]).tobytes()), t=h(np.asarray(P.t[w]).tobytes()), st=h(repr(st).encode()), map1=h(np.ascontiguousarray(m1).tobytes()), map2=h(np.ascontiguousarray(m2).tobytes()))
json.dump(out, open(a.out, 'w'), indent=1); W = out['win'].values()
print(f"{len(ws)} windows, {time.time() - t0:.0f} s; voxels = manifest in {sum(v['sv_manifest_ok'] for v in W)}; in-run repeat map equal in {sum(v['map1'] == v['map2'] for v in W)}; weight file {wf[:8]}, device state {wd[:8]}")
