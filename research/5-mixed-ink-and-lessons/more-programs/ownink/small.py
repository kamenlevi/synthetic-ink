"""small.py: from here on teach.keep in THIS process writes only features and labels (33 MB a set, not 200; the crops come again from their seed), and stops at 4 GB of its own or under 80 GB free on the T9 (the lead 22:37)"""
import os, shutil, numpy as np, teach, lin
if not hasattr(teach, 'wrote'):
    teach.wrote = 0
    def keep(f, V, L):
        need = len(V) * (144 * 68 * 4 + 128 * 128); teach.wrote += need
        if teach.wrote > 4e9 or shutil.disk_usage('DISK/').free - need < 80e9: raise SystemExit('STOP: limit on the T9 reached, nothing written')
        np.save(f + '_l.npy', L); np.save(f + '_feats.npy', lin.feats(V))
    teach.keep = keep
print('small: features and labels only; T9 free', shutil.disk_usage('DISK/').free // 10 ** 9, 'GB')
