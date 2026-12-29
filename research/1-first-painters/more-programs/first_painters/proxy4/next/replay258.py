"""(258) 16dd191e SECTION 5 REPLAY CLASS for a logged paint run and its replay (the painter lab; first use: (256) 4's replay of C2 s511, p4-c2-511 vs p4-c2-511r).
  PASS            = the two weights files' md5s are equal (bitwise);
  NONDETERMINISM  = not PASS, but identical data and start: all of the first N (200) logged batches match by ctl_check.batches (x / y md5 equal, or, where an md5 differs, sums within 1e-6 relative, shapes equal)
                    AND step-1 loss within 1e-5 relative (ctl_check's filed tolerances, imported: ctl_check.py 04631360 unchanged);
  FAULT           = otherwise.
  The final-loss gap goes beside, on the fresh-draw scale ((258) 5): |loss_a - loss_b| next to the band of the arm's seeds when given (--band-from: the 3 seeds' records, SD of their train_loss).
Both runs must be the same arm, seed, steps, trainer md5, F_FE3, hosts and kit, from records + step logs on disk (weights re-hashed). Writes OUT.json (refuses to overwrite).
"""
import argparse, json, os, sys, hashlib, statistics
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
md5f(f'{H}/ctl_check.py') == '04631360aa62b08b796decf406040ab9' or sys.exit('REFUSED: ctl_check.py is not 04631360')
import ctl_check as K
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('orig'); p.add_argument('rep'); p.add_argument('name'); p.add_argument('out'); p.add_argument('--band-from', nargs=3, default=None); p.add_argument('--n', type=int, default=200); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists')
    def load(d):
        J = json.load(open(f'{d}/{a.name}.json')); L = json.load(open(f'{d}/{a.name}.steplog.json')); w = md5f(f'{d}/{a.name}.pt')
        w == J['weights'] and J.get('steplog') == md5f(f'{d}/{a.name}.steplog.json') or sys.exit(f'REFUSED: {d}: weights or step log differ from the record'); return J, L, w
    (A, LA, wa), (B, LB, wb) = load(a.orig), load(a.rep)
    keys = ('arm', 'cell', 'seed', 'steps', 'dry', 'F_FE3', 'hosts', 'kit', 'items', 'c_file')
    all(A.get(k) == B.get(k) for k in keys) and A['code'] == B['code'] and not A['dry'] or sys.exit('REFUSED: the two runs are not the same filed run (settings or code differ)')
    ok, eq, worst = K.batches(LA, LB, a.n); l1 = K.rel(LA['losses'][0], LB['losses'][0]); gap = abs(A['train_loss'] - B['train_loss'])
    cls = 'PASS' if wa == wb else 'NONDETERMINISM' if (ok and l1 <= 1e-5) else 'FAULT'
    band = None
    if a.band_from:
        import glob; pre = a.name.rsplit('__s', 1)[0]; F = [[f for f in glob.glob(f'{d}/{pre}__s*.json') if not f.endswith('.steplog.json')] for d in a.band_from]
        all(len(f) == 1 for f in F) and len({json.load(open(f[0]))['seed'] for f in F}) == 3 or sys.exit('REFUSED: --band-from needs one record each of 3 different seeds'); band = statistics.stdev([json.load(open(f[0]))['train_loss'] for f in F])
    O = dict(cls=cls, rule='(258) 16dd191e 5', name=a.name, weights=[wa, wb], batches_ok=ok, batches_md5_equal=eq, n=a.n, worst_rel_sum=worst, step1_loss=[LA['losses'][0], LB['losses'][0]], step1_rel=l1,
             final_loss=[A['train_loss'], B['train_loss']], final_gap_beside=gap, seed_band_beside=band, gpus=[A.get('gpu'), B.get('gpu')], code=md5f(os.path.abspath(__file__)), ctl_check='04631360aa62b08b796decf406040ab9')
    json.dump(O, open(a.out, 'w'), indent=1); print(cls, '| batches', eq, '/', a.n, 'md5-equal, ok', ok, 'worst', f'{worst:.2e}', '| step-1 rel', f'{l1:.2e}', '| final gap', f'{gap:.6f}', 'band', band, '|', a.out, md5f(a.out))
