"""cgen4 sampler speed test (full-size net, 4-step smoke weights: speed and numerics only). Fixed shapes: square blocks 160 / 224 / 320, batch 1 / 8 / 16. Noise is made on the CPU
"""
import sys, os, json, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]
import numpy as np, torch, gen_cgen4 as g, ctypes; cg4 = g.cg4; OUT = sys.argv[1]; T0 = time.time(); R = dict(torch=torch.__version__, block=[], note='smoke weights'); torch.use_deterministic_algorithms(True); torch.set_num_threads(6)
def fp():
    b = (ctypes.c_uint64 * 64)(); ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage(os.getpid(), 2, ctypes.byref(b)); return b[9] / 2 ** 30
def guard():
    if fp() > 16: R['ABORT'] = f'footprint {fp():.1f} GB'; json.dump(R, open(OUT, 'w'), indent=1); print(R['ABORT'], flush=True); os._exit(3)
ck = f'{g._S}/data/cgen4/smoke_full/full/final.pt'; nc, _ = cg4.load(ck, 'cpu'); nm, _ = cg4.load(ck, 'mps'); P = cg4.Pack(f'{g._S}/data/cgen4/pack_v1', 0, 4)
def job(i, s):
    r = np.random.default_rng([5, i, s]); k = int(r.integers(P.N)); y, x = r.integers(1024 - s + 1, size=2); M = np.zeros((s, s), bool); M[s // 4:3 * s // 4, s // 4:3 * s // 4] = True; T = np.where(M, 200, 0).astype(np.uint8); return np.array(P.sv[k][:, y:y + s, x:x + s]), M, T, i
def gen(net, J, dev, half=False):
    C = [cg4.prep(x, M, T) for x, M, T, _ in J]; c = torch.from_numpy(np.stack([p[0] for p in C])); m = c[:, 34:35]
    z = torch.cat([cg4.color(torch.from_numpy(np.random.default_rng(q[3]).standard_normal((1,) + q[0].shape, dtype=np.float32)), nc.prior) for q in J]) * m; c, m, z = (a.to(dev) for a in (c, m, z))
    with torch.no_grad():
        for k in range(32):
            with torch.autocast('mps', dtype=torch.float16, enabled=half): v = net(z, torch.full((len(J),), k / 32, device=dev), c)
            z = z + v.float() * m / 32
        z = z.cpu().numpy()
    return [np.clip(np.floor((a * cg4.RS + p[3]) * p[2] + p[1]), 0, 255).astype(np.uint8)[:, q[1]] for a, p, q in zip(z, C, J)]
gen(nm, [job(0, 160)], 'mps'); ref = {}; NZ = OUT[:-5] + '_ref.npz'
if sys.argv[2:] == ['again']:                                                            # a second process: same seeds, same bytes?
    z = np.load(NZ); J = [job(i, 160) for i in range(8)]; R = json.load(open(OUT)); R['second_process_identical'] = {str(B): all(np.array_equal(v, z[f'{B}_{i}']) for i, v in enumerate([v for a in range(0, 4 if B == 1 else 8, B) for v in gen(nm, J[a:a + B], 'mps')])) for B in (1, 8)}
    json.dump(R, open(OUT, 'w'), indent=1); print('SECOND PROCESS identical', R['second_process_identical'], flush=True); sys.exit(0)
for s, half in ((160, False), (224, False), (320, False), (160, True)):
    J = [job(i, s) for i in range(16)]
    for B in (1, 8, 16):
        if s == 320 and B == 16: continue
        n = max(B, 4) if B == 1 else B; gen(nm, J[:B], 'mps', half); o = []; t = time.time()
        for rep in range(2): o.append([v for a in range(0, n, B) for v in gen(nm, J[a:a + B], 'mps', half)])
        dt = (time.time() - t) / 2 / n; same = all(np.array_equal(a, b) for a, b in zip(*o)); ref[(s, B, half)] = o[0]; d = None if B == 1 else [int((a != b).sum()) for a, b in zip(o[0], ref[(s, 1, half)])]
        R['block'].append(dict(side=s, batch=B, fp16=half, s_per_block=round(dt, 3), two_runs_identical=same, share_of_voxels_differing_from_batch_1=None if d is None else float(sum(d) / sum(a.size for a in o[0][:4])), footprint_gb=round(fp(), 2))); print(R['block'][-1], flush=True); guard()
def diff(a, b): e = np.concatenate([(p.astype(int) - q).ravel() for p, q in zip(a, b)]); return dict(n_vox=e.size, share_differing=float((e != 0).mean()), max_abs=int(np.abs(e).max()), mean=float(e.mean()), rms=float(np.sqrt((e.astype(float) ** 2).mean())), p999_abs=float(np.percentile(np.abs(e), 99.9)))
J = [job(i, 160) for i in range(4)]; t = time.time(); cpu = [gen(nc, [q], 'cpu')[0] for q in J]; R['cpu_s_per_block_160'] = round((time.time() - t) / 4, 2); R['mps_vs_cpu_160'] = diff(ref[(160, 1, False)], cpu); R['mps_fp16_vs_cpu_160'] = diff(ref[(160, 1, True)], cpu)
np.savez(NZ, **{f'{B}_{i}': v for B in (1, 8) for i, v in enumerate(ref[(160, B, False)])})
R['batch8_vs_batch1_160'] = diff(ref[(160, 8, False)][:4], ref[(160, 1, False)]); a = cg4.generate(nc, [J[0][0]], [J[0][1]], [J[0][2]], [J[0][3]])[0][:, J[0][1]]; R['bench_sampler_on_cpu_equals_cg4_generate'] = bool(np.array_equal(a, cpu[0])); print(json.dumps({k: v for k, v in R.items() if k != 'block'}), flush=True)
k4, _ = cg4.load(f'{g._S}/data/cgen4/smoke/f0/final.pt', 'cpu'); k4m, _ = cg4.load(f'{g._S}/data/cgen4/smoke/f0/final.pt', 'mps'); sv_, nc = nc, k4; q8 = [job(i, 160) for i in range(8)]
m1 = [gen(k4m, [q], 'mps')[0] for q in q8]; m2 = [gen(k4m, [q], 'mps')[0] for q in q8]; R['quarter_net_400_steps_mps_vs_cpu_160'] = dict(diff(m1, [gen(k4, [q], 'cpu')[0] for q in q8]), mps_twice_identical=all(map(np.array_equal, m1, m2))); nc = sv_; print(json.dumps(R['quarter_net_400_steps_mps_vs_cpu_160']), flush=True); json.dump(R, open(OUT, 'w'), indent=1)
F = []; t = time.time(); k = 0                                                            # 10 minutes of judge-like load: 3 shapes, batch 8
while time.time() - t < 600:
    s = (160, 160, 224, 320)[k % 4]; gen(nm, [job(1000 + k * 8 + i, s) for i in range(8)], 'mps'); k += 1; F.append((round(time.time() - t), round(fp(), 2), round(torch.mps.driver_allocated_memory() / 2 ** 30, 2))); guard()
    if k % 10 == 0: print('loop', F[-1], flush=True)
    if time.time() - T0 > 1080: R['cut'] = 'grant time'; break
R['loop'] = dict(batches=k, blocks=8 * k, minutes=round((time.time() - t) / 60, 1), footprint_start=F[0], footprint_max=max(f[1] for f in F), footprint_end=F[-1], series=F[::max(1, len(F) // 30)]); json.dump(R, open(OUT, 'w'), indent=1); print('BENCH_OK', json.dumps(R['loop'])[:600], flush=True)
