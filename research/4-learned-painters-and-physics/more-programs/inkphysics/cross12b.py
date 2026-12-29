"""cross12b.py: cross12.py without the handicap (one middle for the whole scroll, the PLAIN net). DEVELOPMENT, epoch 9's stored numbers, fresh places by lot: IS CALCULATED INK ON THE SCROLL'S OWN PAPYRUS BETTER THAN ANOTHER SCROLL'S REAL INK? For each strange scroll: a rule (stage 384 and all stages) from the REAL letters of the OTHER strange scroll, from calculated ink on its own papyrus, on the other's papyrus, on both, and calculated + borrowed real ink; noise always from the judged scroll itself. Alone, beside the net, and inside the package (g + self + .5 ink)."""
import sys; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,judge5 as J,types; from scipy.linalg import cho_factor,cho_solve
src=open('LABS/inkphysics/code/judge10.py').read(); a_='s.L,s.X,s.T=((a/sd).astype(f4)'; assert src.count(a_)==1; src2=src.replace("mid=J.mid;","mid=lambda a:np.asarray(a);").replace("sd=np.concatenate([s.L,s.T]).std(0)+1e-6; s.L,s.X,s.T=((a/sd).astype(f4) for a in (s.L,s.X,s.T))","md=np.median(s.L,0); s.gl=s.gl-np.median(s.gl); s.gx=np.concatenate([G[i] for i in re]); s.vx=np.repeat(grp[re],36); sd=np.concatenate([s.L-md,s.T-md]).std(0)+1e-6; s.L,s.X,s.T=(((a-md)/sd).astype(f4) for a in (s.L,s.X,s.T))").replace("np.concatenate([(a[o]-np.median(b,0))/sd for a,b,o,*_ in E])","np.concatenate([(a[o]-md)/sd for a,b,o,*_ in E])"); assert src2.count('md=np.median(s.L,0)')==1; b_='s.L,s.X,s.T=(((a-md)/sd)'; assert src2.count(b_)==1; Q=types.ModuleType('Q'); exec(compile(src2.replace(b_,'s.sd=sd; s.md=md; '+b_),'judge10_plain','exec'),Q.__dict__); f4=np.float32; S={sc:Q.Scroll(sc,'e9') for sc in ('P4','0139')}; fm=Q.fm; K=('film','smooth')
def marks(o,cols,sd,what):
    """marks and spreads of scroll o in the units of the judged scroll"""
    k=(o.sd/sd).astype(f4)
    if what=='real': y=np.concatenate([o.Y,o.Yl]); X=np.concatenate([o.X,o.L]); a=(X[y==1]*k)[:,cols]; b=(X[y==2]*k)[:,cols]; return [(a.mean(0)-b.mean(0),Q.cov(a))]
    return [((o.A[n][0]*k)[:,cols].mean(0),Q.cov((o.A[n][1]*k)[:,cols])) for n in K]
for sc,ot in (('P4','0139'),('0139','P4')):
    s,o=S[sc],S[ot]; c=s.c; cn=lambda r:c(r[s.new]); own=cn(s.g)
    def rule(cols,parts):
        def job(x):
            M=[]
            for p in parts:
                if p=='own': M+=[(x['size'](s.A[n][0][~np.isin(s.A[n][2],x['f'])][:,cols].mean(0)),Q.cov(s.A[n][1][~np.isin(s.A[n][2],x['f'])][:,cols])) for n in K]
                else: M+=[(x['size'](a),b) for a,b in marks(o,cols,s.sd,p)]
            return x['solve'](np.mean([a for a,_ in M],0),np.mean([b for _,b in M],0))
        return s.rule(cols,job)
    print(f'\n### judged: {sc}, borrowed from: {ot}. The PLAIN net {c.val(own):.4f}; its own real ink {c.val(cn(s.real(Q.S384))):.4f} (384), {c.val(cn(s.real(Q.ALL))):.4f} (all)',flush=True); keep={}
    for lab,cols,parts in (('calculated ink, own papyrus, 384',Q.S384,('own',)),('REAL ink of the other scroll, 384',Q.S384,('real',)),('REAL ink of the other scroll, all',Q.ALL,('real',)),('calculated ink, other papyrus, 384',Q.S384,('made',)),('calculated ink, both papyri, 384',Q.S384,('own','made')),('calculated own + REAL other, 384',Q.S384,('own','real'))):
        r=rule(cols,parts); keep[lab]=r; print(f'{lab:36s} alone {c.val(cn(r)):.4f} | less the plain net {fm(c.diff(cn(r),own))} | net + .25 of it {fm(c.diff(cn(s.g+.25*r),own))}',flush=True)
    a=keep['calculated ink, own papyrus, 384']; b=keep['REAL ink of the other scroll, 384']; e=keep['REAL ink of the other scroll, all']; print(f'calculated less borrowed real ink, alone: 384 {fm(c.diff(cn(a),cn(b)))}; all stages {fm(c.diff(cn(a),cn(e)))}',flush=True)
