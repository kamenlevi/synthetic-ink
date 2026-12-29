"""mark22.py [real|A|B|C|D|K|M|N] [OUT.npz]: THE COUNT OF the test page ON SQUARES (big/LAY/IN_MARKS.npz, squares22.py; answers and inner numbers of the winner's FINAL net by read13.py). mark20.py does the rule, the partners, the ranges, the luck and the word, unchanged. New is only how marks are found: nine crops are laid side by side to 18 x 18 cells, so a mark may run across crop borders; a mark = 3 or more connected cells (8 neighbours) at -.21 log odds or more in the PLAIN net; ROUND IT = the quiet cells (under -.21) not more than 4 cells (.6 mm) away, 8 or more; its numbers = mean of its cells less mean of those. TRUTH from the labels only to count: REAL .6 or more of its cells inked; FALSE all its cells surely bare, none touching anything else and none at the square's rim (ink might begin one cell further out); else left out. A square not read whole is left out. The rule is taught by the stored strokes and seams (mark20.stored()), the judged winding left out."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,mark20 as M; from scipy import ndimage as ndi
E=np.ones((3,3),int); NEAR=np.ones((9,9),int); f4=np.float32
def marks(R,G,C):
    o=[]
    for i in range(len(G)):
        g=G[i].reshape(18,18); c=C[i].reshape(18,18); q=g<M.T0; l,k=ndi.label(~q,E)
        for a in range(1,k+1):
            m=l==a; z=q&ndi.binary_dilation(m,NEAR)
            if m.sum()<3 or z.sum()<8: continue
            ink=(c[m]==1).mean(); clean=(c[ndi.binary_dilation(m,E)]==2).all() and not (m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any()); x=R[i][m.ravel()]; o.append(dict(crop=i,n=int(m.sum()),loud=float(g[m].mean()),con=float(g[m].mean()-g[z].mean()),x=x.mean(0)-R[i][z.ravel()].mean(0),e=x-x.mean(0),kind=1 if ink>=.6 else 0 if clean else -1))
    return o
M.marks=marks
class Rows:
    """the inner numbers of square i, laid out only when asked for: little memory"""
    def __init__(s,rows,at,sd): s.r,s.at,s.sd=rows,at,sd
    def __len__(s): return len(s.at)
    def __getitem__(s,i): return (s.r[s.at[i]].astype(f4)/s.sd).reshape(3,3,6,6,-1).transpose(0,2,1,3,4).reshape(324,-1)
def squares(z,rows,logit,ix,sd):
    """-> R (Rows), G, C, wind, win of the squares read whole"""
    sq,pos=z['sq'][ix],z['pos'][ix]; o=[]
    for s in np.unique(sq):
        k=np.flatnonzero(sq==s)
        if len(k)!=9: continue
        k=k[np.argsort(pos[k])]; lay=lambda a:a.reshape(3,3,6,6,-1).transpose(0,2,1,3,4).reshape(324,-1); o.append((k,lay(logit[k])[:,0],lay(z['cells'][ix][k])[:,0],int(z['wind'][ix][k[0]]),str(z['win'][ix][k[0]]),str(z['kind'][ix][k[0]])))
    g=lambda i:[x[i] for x in o]; return Rows(rows,g(0),sd),np.array(g(1)),np.array(g(2)),np.array(g(3)),np.unique(g(4),return_inverse=True)[1],np.array(g(5))
CASE=dict(A='false marks look like seams, real ones like made ink: TELLS THEM APART',B='real and false alike in every inner number: WORTH NOTHING',C='real ones truly louder by .8, the inner numbers and made ink carry loudness, nothing else (the checker, L): WORTH NOTHING',D='they differ, but along nothing that made strokes teach: WORTH NOTHING',K='as loud, the papyrus round the FALSE ones louder by .7 in the mean, made ink teaches nothing but loudness (the checker): NO MORE THAN THE PLAIN NET TELLS',N='as K, but the inner numbers carry the net\'s loudness so clearly that rule 1 is the plain contrast itself: never a pass',M='as K, but real ones carry a mark of their own which made ink teaches; the plain contrast alone tells better: must pass')
def fake(case,nw=5):
    r=np.random.default_rng(ord(case)+5); p=160; d=lambda:(lambda e:e/np.sqrt((e**2).mean()))(r.standard_normal(p)); u,s,x,l=d(),d(),d(),d(); n=200; G=r.normal(-3,.6,(n,324)); C=np.full((n,324),2); w=r.integers(0,nw,n); a=.45; add=[]
    for i in range(n):
        real=i%2==0
        if case in 'KMN': G[i]+=r.normal(0 if real else .7,.45)          # the papyrus differs from square to square, so real and false overlap
        for h in range(2):
            m=np.zeros((18,18),bool); y,q=r.integers(1,6)+8*h,r.integers(1,14); m[y:y+3,q:q+r.integers(1,4)]=1; m=m.ravel(); loud=r.normal(.8,.6)+(.8 if case=='C' and real else 0); G[i][m]=np.maximum(loud+r.normal(0,.2,m.sum()),M.T0+.01); C[i][m]=1 if real else 2; v={'A':u if real else s,'B':x,'D':x if real else -x,'M':.45*u if real else 0*u}.get(case); add.append((i,m,v))
    R=r.normal(size=(n,324,p))+({'N':.6}.get(case,.12)*G[...,None]*l if case in 'CKMN' else 0)
    for i,m,v in add:
        if v is not None: R[i][m]+=a*v
    mk=l if case in 'CKN' else u
    def st(k,q_): q=r.normal(size=(k,36,p)); g=r.normal(-3,.8,(k,36)); o=np.zeros((k,36),bool); o[:,[7,8,13,14,19]]=True; q[o]+=a*(.7*q_+.7*d()); return q.astype(f4),g,o,r.integers(0,nw,k)
    return dict(R=R.astype(f4),G=G,C=C,wind=w,win=np.arange(n)//2,ink=st(200,mk),seam=st(36,s),S0=np.eye(p,dtype=f4))
if __name__=='__main__':
    a=sys.argv[1]; say=lambda x:print(x,flush=True)
    if a in CASE: print('CASE',a+',',CASE[a]); M.count(fake(a),say)
    elif a=='real':
        import os,hashlib,judge5 as J; f=f'{J.H}/FILED_MARKS_PASS.txt'; assert os.path.exists(f),'the rule waits for the checker'; D=M.stored(); fi=f'{J.H}/big/LAY/IN_MARKS.npz'; z=np.load(fi); z={k:z[k] for k in z.files if k!='v'}; o=np.load(sys.argv[2]); assert str(o['md5_in'])==hashlib.md5(open(fi,'rb').read()).hexdigest(),'answers to another list'; R,G,C,w,v,k=squares(z,o['rows'],o['logit'],o['i'],D['sd']); print(len(G),'squares read whole:',{q:int((k==q).sum()) for q in 'SBL'}); D.update(R=R,G=G,C=C,wind=w,win=v); M.count(D,say)
