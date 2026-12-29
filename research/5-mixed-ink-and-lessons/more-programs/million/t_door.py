"""self-test of door.py on the trainers' own stream (real1.py's Stream, 6 windows of kit_P4B; half P4A only)"""
import sys, os, time; sys.path[:0] = ['LABS/scale128/code', os.path.dirname(os.path.abspath(__file__))]
import numpy as np, real1s as S, door as X, mill as M; R = S.R; Q = R.Q; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True))
def halt(f):
    try: f(); return False
    except SystemExit as e: return 'REFUSED' in str(e)
def one(s, k): V, L, A = np.empty((16, 17, 128, 128), np.uint8), np.empty((16, 128, 128), np.uint8), np.empty((16, 7), np.float32); s.at(k, V, L, A); return V, L, A
if __name__ == '__main__':
    f = f'{X.OUT}/BOOK_test.npz'; B = M.Bank(); P = M.Plan(B, 3); RR = [P.next() for _ in range(60)]; X.save(RR, f, 'all', 3, P); K = X.Book(f); del B, P
    R2, px, a2, torch = Q.frozen(); Z = R2.A.Data(f'{Q.P4D}/kits/kit_P4B', 0); names = [n for n in Z.names][20:26]; pool = R.Pool(Z, px, px.us(), names); b = R.Stream([pool], 511, px, R2.C); d = X.Door(b, K, .5); a, c = one(b, 3), one(d, 3)
    keep = [0, 1, 2, 3, 8, 9, 10, 11]; new = [4, 5, 6, 7, 12, 13, 14, 15]; say('half of the letter crops and as many bare ones are made, the others are the stream\'s own, bit for bit', all((x[keep] == y[keep]).all() for x, y in zip(a, c)) and all((a[0][i] != c[0][i]).any() for i in new))
    say('made letters are labelled ink only, twins bare only', all(set(np.unique(c[1][i])) == {1, 255} for i in new[:4]) and all(set(np.unique(c[1][i])) == {0, 255} for i in new[4:])); say('letter and twin carry the same outline, turn, mirror and jitter', all(((c[1][i] == 1) == (c[1][i + 8] == 0)).all() and (c[2][i, 2:] == c[2][i + 8, 2:]).all() for i in new[:4]))
    n = [d.first(k + 1) - d.first(k) for k in range(15)]; say(f'60 letters last {d.steps()} steps at a share of .5, then the door refuses', d.steps() == 15 and sum(n) == 60 and halt(lambda: one(d, 15))); e = X.Door(b, K, .3); say(f'a share of .3 gives 2.4 letters a batch on average ({np.mean([e.first(k + 1) - e.first(k) for k in range(20)]):.2f})', abs(e.first(20) - 48) < 1)
    q = one(X.Door(b, X.Book(f), .5), 3); say('the same batch again, bit for bit', all((x == y).all() for x, y in zip(c, q)))
    r = R.Ahead([d], 2, 4); h = [r.batch() for _ in range(4)]; say("the trainers' two helper processes give the same batches as one", all((x == y[0]).all() for k in (1, 3) for x, y in zip(one(d, k), h[k])))
    x, y = R.finish(*(torch.from_numpy(v) for v in c), torch); say('the trainers\' own finish() takes them, all px finite', bool(torch.isfinite(x).all()) and x.shape == (16, 17, 128, 128))
    z = d.equal(15); print(z); say('equal letters: 60 made ones, none twice, count as 60', abs(z['equal_made_alone'] - 60) <= 6 and z['ink_px_taken_more_than_once'] == '0.0%')
    t = time.process_time(); [d.made(i) for i in range(20, 50)]; print(f'{(time.process_time() - t) / 30 * 1e3:.0f} ms a letter with its twin, out of the book; book {os.path.getsize(f) / 60 / 1e3:.1f} kB a letter')
    print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(not all(ok))
