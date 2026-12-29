"""mps_try.py [cpu|mps]: do the kill test's full-size readers run on this Mac's graphics card, and give the CPU's answer? Random weights on top of the public reader, made-up crops (noise with a blob). No letter, no map of a real spot, no trained reader of the test. Prints seconds a crop, memory, and the largest gap to the CPU."""
import sys, time; sys.path.insert(0, 'LABS/scale128/code'); import kill3 as K, numpy as np, torch; torch.set_num_threads(2)
R2, px, a2, _ = K.Q.frozen(); g = np.random.default_rng(3); n = 32; X = np.clip(g.normal(120, 30, (n, 17, 128, 128)), 0, 255).astype(np.uint8); X[:, 5:12, 40:80, 40:80] = np.clip(X[:, 5:12, 40:80, 40:80].astype(float) + 25, 0, 255); st = np.tile(np.array([[120., 30.]], np.float32), (n, 1)); M = np.zeros((n, 128, 128), bool); M[:, 40:80, 40:80] = True
for kind in (None, 'D', 'H'):
    torch.manual_seed(5); m = K.grow(K.Q.reader(511, px, a2, torch), kind, 5)
    if kind: torch.manual_seed(6); torch.nn.init.normal_(m.addon.o.weight, 0, .05)
    m = m.eval(); t = time.time(); k = 4 if kind == 'H' else 8; c = K.measure(m, X[:k], st[:k], M[:k], 'cpu', bs=2); tc = (time.time() - t) / k; line = f'{kind or "today"}: CPU {tc:.2f} s a crop, two threads'
    if len(sys.argv) > 1 and sys.argv[1] == 'mps':
        m = m.to('mps'); K.measure(m, X[:16], st[:16], M[:16], 'mps'); t = time.time(); o = K.measure(m, X, st, M, 'mps'); line += f' | card {(time.time() - t) / n:.3f} s a crop, largest gap to the CPU {np.abs(o[:k] - c).max():.2e}, finite {np.isfinite(o).all()}, card memory {torch.mps.driver_allocated_memory() / 1e9:.1f} GB'; m = m.to('cpu'); torch.mps.empty_cache()
    print(line, f'| {K.foot():.0f} MB', flush=True); del m
