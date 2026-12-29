"""lab inkphys loop/maskcnn.py: the mask control for the CNN. Real letters only. Same halvings and seeds as the rehearsal's real-against-real repeats 0 to 5; class 1's letters carry painted letters' masks (maskctl/F_painted_HALF.npz, made for the features' control). fitcnn.py then exchanges the masks between the classes exactly as in a round.

Word per cell: INSIDE / ABOVE / BELOW the real-against-real interval of one test, from the rehearsal's 12 repeats. Any ABOVE = the CNN cells give no absolute word; BELOW = that cell cannot say REACHED; all inside = closed (the judge 11:32:31)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *
O = f'{HERE}/maskctl'; NS = 6
def rrt(h): return {t['id']: t for v in ('near', 'RRX') for t in json.load(open(f'{HERE}/mock1/TASKS_{h}_{v}.json'))['tasks'] if t['id'].startswith('RR|') and 'cnn' in t['fam']}
def plan(h):
    at = {int(q): i for i, q in enumerate(np.load(f'{O}/F_painted_{h}.npz')['idx'])}; T = [t | dict(id='MASK' + k[2:], B=f'{O}/F_painted_{h}.npz', ib=[at[i] for i in t['ib'] if i in at], src_ib=[i for i in t['ib'] if i in at]) for k, t in rrt(h).items() if int(k.split('|')[2]) < NS]; len(T) == 2 * NS or stop('tasks'); json.dump(dict(tasks=T), open(f'{O}/TASKS_{h}_mask.json', 'x')); print(h, len(T))
def read():
    fo = f'{O}/READ_cnn.json'; os.path.exists(fo) and stop('exists: one reading'); out = dict(code=md5f(os.path.abspath(__file__)), cells={}); w = []
    for h in ('P4A', 'P4B'):
        pl = np.load(f'{HERE}/mock1/F_REAL_{h}.npz')['place']; B = Boot(np.unique(pl)); R = rrt(h); Q = {}
        for v in ('near', 'RRX'): z = np.load(f'{HERE}/mock1/P_cnn_{h}_{v}_0.npz'); str(z['tasks_md5']) == md5f(f'{HERE}/mock1/TASKS_{h}_{v}.json') or stop('tasks'); Q.update({k: z[k] for k in z.files if k.startswith('RR|')})
        f = f'{O}/TASKS_{h}_mask.json'; z = np.load(f'{O}/P_cnn_{h}_mask.npz'); str(z['tasks_md5']) == md5f(f) or stop('tasks'); T = {t['id']: t for t in json.load(open(f))['tasks']}
        for fr in ('crop', 'window'):
            L = lambda D, P, key: [(np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))], P[k], np.r_[pl[t['ia']], pl[t[key]]], np.full(len(t['ia']) + len(t['ib']), -1)) for k, t in D.items() if k.split('|')[1] == fr]
            r = rr(L(R, Q, 'ib'), B); m = Cell(L(T, z, 'src_ib'), B); x = diff(m, Cell([q for q, k in zip(L(R, Q, 'ib'), [k for k in R if k.split('|')[1] == fr]) if int(k.split('|')[2]) < NS], B)); c = 'INSIDE' if r['lo'] <= m.auc <= r['hi'] else 'ABOVE' if m.auc > r['hi'] else 'BELOW'; w.append(c); out['cells'][f'{h} cnn {fr}'] = dict(real_vs_real=r, masked=m.d(), masked_minus_rr=x, word=c); print(f'{h} cnn {fr:6s} masked {m.auc:.3f} [{m.lo:.3f}, {m.hi:.3f}] | real-vs-real mean {r["mean"]:.3f}, one test [{r["lo"]:.3f}, {r["hi"]:.3f}] | {c} | masked - unmasked, same halvings {x["d"]:+.3f} [{x["lo"]:+.3f}, {x["hi"]:+.3f}]')
    out['WORD'] = 'MASK-CONFOUNDED: the CNN cells give no absolute word' if 'ABOVE' in w else 'NOT CLOSED: no REACHED in ' + ', '.join(k for k, c in out['cells'].items() if c['word'] == 'BELOW') + ' (CANNOT TELL instead)' if 'BELOW' in w else 'CLOSED'; json.dump(out, open(fo, 'w'), indent=1); print('WORD (CNN)', out['WORD'], fo, md5f(fo))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); plan(sys.argv[2]) if sys.argv[1] == 'plan' else read()
