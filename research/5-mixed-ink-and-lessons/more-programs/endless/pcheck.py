"""lab endless pcheck.py N: N joined letters (n24 and c24 of see3.py, same seeds) as a file for lab inkspec's paintcheck.py a6313934. No reader."""
import sys; NN = int(sys.argv[1]); sys.argv = ['see3', 'none']; exec(open('LABS/endless/code/see3.py').read().split("\nif __name__ ==")[0])
S = side(); M = J2.Maker(); J = S.J[np.linspace(0, len(S.J) - 1, NN).astype(int)]; o = {a: ([], [], []) for a in ('n24', 'c24')}; H = []
for i in J:
    V, _, _, _ = crops3(M, S, i); H.append(V[0]); g = np.random.default_rng([950000, int(i), 4])
    for _ in range(200):
        sn, src = M.shape(g)
        if ((sn <= 0) & BOX).sum() >= 400 and all(M.place[q] != S.place[i] for q in src): break
    for a, d in (('n24', sn), ('c24', S.sd[i])): [l.append(v) for l, v in zip(o[a], (V[N3.index(a)], V[N3.index(a + '_t')], d))]
for a, (k, b, d) in o.items(): np.savez(f'{HR}/out/PC_{a}.npz', host=np.array(H, np.uint8), ink=np.array(k, np.uint8), bare=np.array(b, np.uint8), sd=np.array(d, np.float32), scale=np.array([S.st[S.win[i]] for i in J]), place=S.place[J])
print('made', NN)
