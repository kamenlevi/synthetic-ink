import numpy as np, sys
s=sys.argv[1]; B='LABS/learned3/big'; z=np.load(f'{B}/GN_{s}_0of1.npz'); [np.save(f'{B}/RM_{s}_{a}.npy', z[k]) for a,k in (('real','real'),('host','host'),('paint','0'))]; np.savez(f'{B}/IN_{s}.npz', place=z['place'], fit=z['fit']) if s=='B' else None
