"""lesson211.py TEACH FOOD SEED : ink_lesson.py's reader and settings (96dfc8aa), 500 steps; taught on FOOD (own|made|other) of place TEACH, answers stored for the real strokes of the other place. Start with python -P through mem_gate."""
import sys; p='LABS/sameink/ink_lesson.py'; s=open(p).read(); t,f,seed=sys.argv[1:4]; j={'PLACE_A':'PLACE_B','PLACE_B':'PLACE_A'}[t]; assert f in ('own','made','other')
a="def load(k): z=[np.load(f) for f in sorted(glob.glob(f'{D}T_{k}_*.npz'))]; return np.concatenate([a['x'] for a in z]),np.concatenate([a['y'] for a in z])"; assert s.count(a)==1
s=s.replace(a,"def load(k):\n    fs={'own':[f'F211_%s_own.npz'],'made':[f'F211_%s_made.npz'],'other':['T_real_0.npz','T_more_0.npz'],'judge':[f'F211_%s_own.npz']}[k]; z=[np.load(D+q) for q in fs]; return np.concatenate([a['x'] for a in z]),np.concatenate([a['y'] for a in z])"%(t,t,j)).replace("P_{arm}_{seed}.npy","P211_%s_{arm}_{seed}.npy"%t)
sys.argv=[p,f,seed,'500']; exec(compile(s,p,'exec'))
