""""""
import sys; sys.path.insert(0, '.'); from read import *; from scipy.stats import spearmanr
J = json.load(open(sys.argv[1]))['tasks']; a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
for t in J:
    if t['id'] in a.files and t['id'] in b.files: y = np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))]; A = [wauc(y, z[t['id']], np.ones((1, len(y))))[0] for z in (a, b)]; print(t['id'], f'AUC {A[0]:.4f} {A[1]:.4f} diff {A[1] - A[0]:+.4f} | Spearman {spearmanr(a[t["id"]], b[t["id"]])[0]:.3f} | largest score difference {np.abs(a[t["id"]] - b[t["id"]]).max():.2f} (score SD {a[t["id"]].std():.2f})')
