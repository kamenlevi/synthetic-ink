"""lab inkphys loop/read.py: scores -> AUCs, intervals, words. Shared by the mock and every round.
AUC of a cell = mean over the seeds' out-of-fold AUCs. Interval = +-1.96 sqrt(place bootstrap^2 + between-seed variance / seeds); a place is drawn with all its real and painted letters; painted letters are also drawn by donor outline (a letter's weight = its place's times its donor's), because about 600 donors serve about 1 200 painted letters. The same draws serve every version (paired)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
NB = 1000; TOP = .56; META = ('tasks_md5', 'code', 'cnn3', 'dev', 'pre')          # META = what a score file holds besides scores
def wauc(y, p, W):
    """weighted AUC for every row of W (draws x letters); ties count half"""
    o = np.argsort(p, kind='stable'); y, W, q = y[o], W[:, o], p[o]; w1, w0 = W * (y == 1), W * (y == 0); c = np.cumsum(w0, 1); _, st = np.unique(q, return_index=True); en = np.r_[st[1:], len(q)] - 1; g = np.repeat(np.arange(len(st)), np.diff(np.r_[st, len(q)])); hi = c[:, en][:, g]; lo = np.where(st[g] > 0, c[:, np.maximum(st[g] - 1, 0)], 0); return (w1 * (hi + lo) / 2).sum(1) / (w1.sum(1) * w0.sum(1))
class Boot:
    def __init__(s, places, seed=3, donors=()): s.u = np.unique(places); s.M = np.random.default_rng(seed).multinomial(len(s.u), np.ones(len(s.u)) / len(s.u), NB).astype(float); s.v = np.unique(donors).astype(int); s.N = np.random.default_rng(seed + 100).multinomial(len(s.v), np.ones(len(s.v)) / len(s.v), NB).astype(float) if len(s.v) else None
    def W(s, pl, don):
        w = s.M[:, np.searchsorted(s.u, pl)]; q = don >= 0; w[:, q] *= s.N[:, np.searchsorted(s.v, don[q])] if q.any() else 1; return np.r_[np.ones((1, len(pl))), w]          # row 0 = the data as they are
class Cell:
    """L = [(y, scores, place, donor)], one per seed / split"""
    def __init__(s, L, B): A = np.array([wauc(y, p, B.W(pl, don)) for y, p, pl, don in L]); s.each = A[:, 0]; s.auc = float(A[:, 0].mean()); s.draw = A[:, 1:].mean(0); s.all = A[:, 1:]; s.vs = float(A[:, 0].var(ddof=1) / len(A)) if len(A) > 1 else 0.; s.se = float(np.sqrt(s.draw.var() + s.vs)); s.lo, s.hi = s.auc - 1.96 * s.se, s.auc + 1.96 * s.se
    def d(s): return dict(auc=round(s.auc, 4), lo=round(s.lo, 4), hi=round(s.hi, 4), se=round(s.se, 4), seeds=[round(float(x), 3) for x in s.each])
def rr(L, B):
    """the real-against-real interval: what ONE such test gives (each random halving, each place draw)"""
    c = Cell(L, B); lo, hi = np.quantile(c.all, [.025, .975]); return dict(mean=round(c.auc, 4), se=round(c.se, 4), lo=round(float(lo), 4), hi=round(float(hi), 4), seeds=[round(float(x), 3) for x in c.each])
def diff(on, off):
    d = on.auc - off.auc; se = float(np.sqrt((on.draw - off.draw).var() + on.vs + off.vs)); return dict(d=round(d, 4), lo=round(d - 1.96 * se, 4), hi=round(d + 1.96 * se, 4), se=round(se, 4), mde80=round(2.8 * se, 4))
def word_target(c, r):
    if r['lo'] <= c.auc <= r['hi'] and c.hi <= TOP: return 'REACHED'          # wins where both hold (the judge 08:55:47)
    return 'NOT REACHED' if c.auc > r['hi'] or c.auc - 2.73 * c.se > .5 else 'CANNOT TELL'          # 2.73 = two-sided .05 / 8 cells
def word_onoff(ds): return 'BETTER' if all(d['hi'] < 0 for d in ds) else 'WORSE SOMEWHERE' if any(d['lo'] > 0 for d in ds) else 'NOT SHOWN'
def gather(tasks, preds, drop=()):
    """tasks = the round's task files (one per version; the first also holds the controls); every score file must belong to one of them and every task must have its score. A letter without a score (bal.py could not give it a partner's mask) is left out; drop = windows left out (the final word's second print)"""
    md = {md5f(f) for f in tasks}; J = [t for f in tasks for t in json.load(open(f))['tasks']]; P = {}
    for fam, fs in preds.items():
        for f in fs:
            z = np.load(f); str(z['tasks_md5']) in md or stop('scores of other tasks: ' + f)
            for k in z.files:
                if k not in META: (fam, k) in P and stop(f'double score {fam} {k}'); P[fam, k] = z[k]
    pc = {}; pl = lambda f: pc.setdefault(f, np.load(f)['place']); wc = {}; wn = lambda f: wc.setdefault(f, np.load(f)['win']); out = {}
    for t in J:
        for fam in t['fam']:
            (fam, t['id']) in P or stop(f'missing {fam} {t["id"]}'); a, b = t['ia'], t['ib']; name, fr, _ = t['id'].split('|'); p = P[fam, t['id']]; q = np.isfinite(p) & ~np.isin(np.r_[wn(t['A'])[a], wn(t['B'])[b]], list(drop)); out.setdefault((fam, name, fr), []).append(tuple(x[q] for x in (np.r_[np.zeros(len(a)), np.ones(len(b))], p, np.r_[pl(t['A'])[a], pl(t['B'])[b]], np.r_[donors(t['A'], a), donors(t['B'], b)])))
    return out, Boot(sorted({x for f in {t['A'] for t in J} | {t['B'] for t in J} for x in pl(f).tolist()}), donors=sorted({x for l in out.values() for q in l for x in q[3].tolist() if x >= 0}))
