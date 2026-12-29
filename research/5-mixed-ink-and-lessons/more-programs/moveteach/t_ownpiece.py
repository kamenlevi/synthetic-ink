"""t_ownpiece.py: in my Paris 4 and 0139 folders, how many letters lie on another place of their own PIECE? (the judge's term of 14:34:55, given after moved_1 and moved_2 were made)"""
import numpy as np
for d in ('moved_1', 'moved_2', 'moved139_2'):
    Z = np.load(f'DISK/Prizes/READERWORK9_moved/{d}/LETTERS.npz'); w = Z['windows'].astype(str); s = np.array([q.split('_')[2] if '139' in d else q.split('_')[1] for q in w]); L = Z['laid']; g = s[Z['crop'][L[:, 0], 0]]; o, p = s[L[:, 2]], s[L[:, 5]]; same = o == g; print(d, 'pieces', len(set(s)), '| letters on their own piece', same.sum(), 'of', len(L), f'{same.mean():.1%}', 'crops', len(set(L[same, 0].tolist())), '| bare patches on their own piece', (p == g).sum(), f'{(p == g).mean():.1%}')
