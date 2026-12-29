"""counts.py ARM ...: on stub.py's small pool: letter sizes and widths, and how many painted letters stay invisible at a given strength factor. Outlines and 0211 host px are real; strengths are drawn as version 2's in identity_r2 (mean .76, sd .64); Paris 4's papyrus is made up. Visible = the strongest layer changes by >= 1 grey on average over the letter."""
import sys; ARM = sys.argv[1:]; sys.argv = ['x', '0', '2']; exec(open('LABS/loop_r3/tests/stub.py').read().split("run('parent'")[0])
def th2(K): c, _ = cv2.findContours(np.pad(K.astype(np.uint8), 1), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); return 2 * float(K.sum()) / max(sum(cv2.arcLength(x, True) for x in c), 1)
for m in ARM:
    b, x = (m.split('+') + [''])[:2]; d = dict(dl(b), **(json.loads(x) if x else {})); _, E = run(m, d, 40); A, W, Z, G, H_ = [], [], [], [], {}
    for e in E:
        B = np.asarray(e['B']).astype(int)
        for K, u in ((e['Ka'], e['ua']), (e['Kb'], e['ub'])): K = np.asarray(K, bool); D = np.asarray(u).astype(int) - B; t = np.abs(D[:, K].mean(1)).max(); A.append(K.sum()); W.append(th2(K)); G.append(t); Z.append(not D.any())
    print(f'  {m}: {len(A)} letters, area median {np.median(A):.0f} (quartiles {np.percentile(A, [25, 75]).round().tolist()}), width median {np.median(W):.1f}; largest layer change median {np.median(G):.2f} grey; no px changed {np.mean(Z):.3f}; under 1 grey {np.mean(np.array(G) < 1):.3f}', flush=True)
