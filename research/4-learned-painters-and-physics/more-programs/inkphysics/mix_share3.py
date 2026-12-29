"""mix_share3.py: mix_share2.py with the last control: maps of TWO NETS ON THE SAME REAL LOT added (what a second net brings by itself). Lots given."""
import sys; src=open('LABS/inkphysics/code/mix_share2.py').read(); src=src.replace("('real','mix','bmix','calc2')","('real','mix','bmix','calc2','realb')").replace("\nS={}; ab=[]","\nA['maps added: two nets, same real lot']=lambda s,j:rk(M[f'real_{s}'][j])+rk(M[f'realb_{s}'][j])\nS={}; ab=[]",1)
src+="""
a,b='maps added: real + calculated','maps added: two nets, same real lot'
if b in S: d=[v(a,i)-v(b,i) for i in D1]; g=[v(a,i)-v(b,i) for i in D2]; print(f'calculated net as partner less a second real net on the same lot: {v(a,al)-v(b,al):+.4f} windows [{np.percentile(d,2.5):+.4f}, {np.percentile(d,97.5):+.4f}] windings [{np.percentile(g,2.5):+.4f}, {np.percentile(g,97.5):+.4f}]')
"""
exec(src)
