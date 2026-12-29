"""random share of painted patches for the ruler. sub.py IN SIDE N OUT"""
import sys, numpy as np; f, s, n, o = sys.argv[1:]; z = np.load(f); I = np.sort(np.random.default_rng([900020, ord(s)]).permutation(len(z['idx']))[:int(n)]); np.savez(o, idx=z['idx'][I], X=z['X'][I]); print(len(I))
