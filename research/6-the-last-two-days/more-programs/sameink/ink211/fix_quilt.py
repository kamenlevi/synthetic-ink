p='LABS/sameink/ink211/lay8.py'; s=open(p).read()
a="e=float((((A2-C[(slice(None),)+sl])**2*wz).sum(0)/wz.sum())[have].mean()) if have.sum()>30 else 0.; best.append((e,b,A2))"; assert s.count(a)==1
s=s.replace(a,"e=unlike(A2,C[(slice(None),)+sl],have,wz) if have.sum()>30 else 0.; best.append((e,b,A2))")
s=s.replace("def quilt(D,j,me,m,ff,lv,E,r,pool,tries=70):",'''def unlike(A,C,k,wz):
    """1 less the likeness in the overlap: not the plain difference, which always picks the smoothest patch and wears the ink away"""
    a,c=A[:,k],C[:,k]; a=a-a.mean(1,keepdims=True); c=c-c.mean(1,keepdims=True); w=wz[:,0,0][:,None]; return 1-float((w*a*c).sum()/np.sqrt((w*a*a).sum()*(w*c*c).sum()+1e-6))
def quilt(D,j,me,m,ff,lv,E,r,pool,tries=70):''',1)
open(p,'w').write(s); import ast; ast.parse(s); print('ok')
