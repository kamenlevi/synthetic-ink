"""AFTER the read, exploratory, changes no word: did the module's twin sink, or does the near spot stand high? From READ_QUILT3's six saved files only"""
import sys; sys.argv = ['x', 'none']; sys.path.insert(0, 'LABS/match/code'); from base import *; from read_clear import Boot
for tag, arms in (('QU', ['real', 'near', 'far1', 'far2', 'ink32', 'twin32']), ('QW', ['real', 'near', 'far1', 'far2', 'ink0139', 'twin0139', 'inkP4', 'twinP4'])):
    E = []
    for s in (511, 512, 513):
        p = [np.load(f'{HERE}/out/{tag}_{s}_{c}.npz') for c in (0, 1)]; r = np.concatenate([g['r'] for g in p]); pl = np.concatenate([g['place'] for g in p]); pool = np.sort(r[:, 1:4].ravel()); E.append((np.searchsorted(pool, r, 'left') + np.searchsorted(pool, r, 'right')).mean(-1) / 2 / len(pool))
    e = np.mean(E, 0); a = {n: k for k, n in enumerate(arms)}; B = Boot(pl); f = lambda v: '%+.3f [%+.3f, %+.3f]' % B(v)[:3]; far = e[:, 2:4].mean(1); print(tag, 'letters', len(pl), '| near', round(e[:, 1].mean(), 3), 'far spots', round(far.mean(), 3), '| far spots - near', f(far - e[:, 1]), '| real - far spots', f(e[:, 0] - far))
    for n in arms[4:]: print('   ', n, '- near', f(e[:, a[n]] - e[:, 1]), '| - the two far spots', f(e[:, a[n]] - far))
