"""final_d2.py: TEST D2 by the test page, one run."""
import sys,os,json,hashlib,time; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import numpy as np,bench as BE,feats as FE,habit as HA,pub; from scipy import ndimage as ndi
H=pub.H; A_='DISK/Prizes/atra9'; md=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest(); DRY='dry' in sys.argv; assert DRY or md(f'{H}/FILED_D2.md') in open(f'{H}/FILED_D2.md5').read() and md(os.path.abspath(__file__)) in open(f'{H}/FILED_D2.md5').read(),'rule or program not filed'; out=open(f'{H}/out/D2_{"DRY" if DRY else "WORD"}.txt','a'); say=lambda *a:(print(*a,flush=True),print(*a,file=out,flush=True))
z9=np.load(f'{H}/out/LOOK_a.npz'); real0139=z9['real']*1.
def run(nm,packs):
    D=[]
    for pk in packs:
        N=json.load(open(f'{A_}/{pk}/names.json')); lab=np.load(f'{A_}/{pk}/b0.npy',mmap_mode='r')
        for i,r in enumerate(N):
            z=np.load(f'{H}/big/D2/{pk}_{i}.npz'); ok=ndi.binary_erosion(np.pad(z['n']>.9,1,constant_values=True),iterations=1)[1:-1,1:-1]
            if ok.sum()<200: continue
            D.append(dict(seg=r['seg'],ok=ok,X=z['X'],Y=dict({q[2:]:z[q] for q in z.files if q[:2]=='Y_'},range=np.load(f'{H}/big/D2/R_{pk}_{i}.npz')['Y']),M=z['M_calc'],full=z['full'],lab=(lab,i)))
    sd=np.sqrt(np.mean([BE.level(d['X'],d['ok'])[d['ok']].var(0) for d in D],0)); [d.update(Z=BE.smooth(BE.level(d['X'],d['ok'],sd),d['ok']),Q={q:BE.smooth(BE.level(d['Y'][q],d['ok'],sd),d['ok']) for q in d['Y']}) for d in D]; made=lambda d:d['ok']&(d['full']>.9)&(d['M']>.3*np.median(d['M'][d['full']>.9])) if (d['full']>.9).any() else np.zeros((64,64),bool)
    for d in D: d['P']={q:(d['Q'][q]-d['Z'])[made(d)] for d_ in (0,) for q in d['Q']}
    for q_,d in enumerate(D):
        if DRY: r_=np.random.default_rng(q_); I=ndi.gaussian_filter(r_.standard_normal((64,64)),3); I=(I>np.quantile(I,.95))*1.; J=1-I
        else: I,J=FE.cells(np.asarray(d['lab'][0][d['lab'][1]]))
        d['a'],d['b']=d['ok']&(I>.6)&(I+J>.9),d['ok']&(J>.9)&(I<.02)          # labels opened here
    U=[d for d in D if d['a'].sum()>8 and d['b'].sum()>50]; seg=np.array([d['seg'] for d in D]); K=['real, all','real, as many cells','CALCULATED, RANGE','CALCULATED, SAME','nophase','other','hand-written look',"0139's real look"]; S={k:np.zeros((len(D),2)) for k in K}; rng=np.random.default_rng(5); L=[]
    for s in np.unique(seg):
        tr=[d for d in D if d['seg']!=s]; Zc=np.concatenate([d['Z'][d['ok']][::3] for d in tr]); C=np.cov(Zc.T); A=C+.05*np.trace(C)/42*np.eye(42); u=[d for d in tr if d['a'].sum()>8 and d['b'].sum()>50]; n0=5414; hw=np.zeros(42); hw[[32,33,38,39]]=-1; hw[2]=1; ws={'real, all':[BE.fit(np.concatenate([d['Z'][d['a']] for d in u]),np.concatenate([d['Z'][d['b']][::3] for d in u]))],'real, as many cells':[],"0139's real look":[np.linalg.solve(A,real0139)],'hand-written look':[np.linalg.solve(A,hw)]}
        for _ in range(20):
            n=0;k=[]
            for j in rng.permutation(len(u)):
                k.append(u[j]); n+=u[j]['a'].sum()
                if n>=n0: break
            ws['real, as many cells'].append(BE.fit(np.concatenate([d['Z'][d['a']] for d in k]),np.concatenate([d['Z'][d['b']] for d in k])))
        for q,k in (('range','CALCULATED, RANGE'),('calc','CALCULATED, SAME'),('nophase','nophase'),('other','other')): ws[k]=[np.linalg.solve(A,np.concatenate([d['P'][q] for d in tr]).mean(0))]
        for i in np.flatnonzero(seg==s):
            d=D[i]
            if d['a'].sum()<4 or d['b'].sum()<50: continue
            for k,w in ws.items(): S[k][i]=[np.mean([BE.auc_w(d['Z']@x,d['a'],d['b']).sum() for x in w]),d['a'].sum()]
    say(f'\n{nm}: {len(D)} windows, {len(np.unique(seg))} pieces; calculated cells {sum(len(d["P"]["calc"]) for d in D)}, real inked cells {sum(d["a"].sum() for d in U)}'); use=S['real, all'][:,1]>0
    for title,g in (('whole windows',np.arange(len(D))),('whole pieces',np.unique(seg,return_inverse=True)[1])):
        ug=np.unique(g[use]); den=np.array([S['real, all'][use&(g==x),1].sum() for x in ug]); r=np.random.default_rng(1); jj=r.integers(0,len(ug),(4000,len(ug))); num={k:np.array([S[k][use&(g==x),0].sum() for x in ug]) for k in K}; V={k:num[k][jj].sum(1)/den[jj].sum(1) for k in K}; m={k:num[k].sum()/den.sum() for k in K}; say(f' {title} drawn again ({len(ug)}), {int(den.sum())} inked cells judged')
        for k in K:
            q=np.percentile(V[k],(2.5,97.5)); t=f'  {k:22s} {m[k]:.4f} [{q[0]:.4f}, {q[1]:.4f}]'
            for ref in ('real, as many cells','real, all'): x=(V[k]-.5)/(V[ref]-.5); t+=f'   of "{ref}" {(m[k]-.5)/(m[ref]-.5):+.3f} [{np.percentile(x,2.5):+.3f}, {np.percentile(x,97.5):+.3f}]'
            say(t)
        LO=globals().setdefault('LO',{}); LO[nm,title]={c:np.percentile((V[c]-.5)/(V['real, as many cells']-.5),2.5) for c in ('CALCULATED, RANGE','CALCULATED, SAME')}
        if title=='whole windows':
            M_=m; qa={c:np.percentile((V[c]-.5)/(V['real, all']-.5),(2.5,97.5)) for c in ('CALCULATED, RANGE','CALCULATED, SAME')}
            for c,ref in (('nophase','CALCULATED, SAME'),('other','CALCULATED, SAME'),('hand-written look','CALCULATED, RANGE'),('CALCULATED, SAME','CALCULATED, RANGE')): x=np.percentile(V[c]-V[ref],(2.5,97.5)); say(f'   {c} less {ref}: {m[c]-m[ref]:+.4f} [{x[0]:+.4f}, {x[1]:+.4f}]')
    for c in ('CALCULATED, RANGE','CALCULATED, SAME'): sh=(M_[c]-.5)/(M_['real, as many cells']-.5); lo=min(LO[nm,'whole windows'][c],LO[nm,'whole pieces'][c]); al=(M_[c]-.5)/(M_['real, all']-.5); w_='NO WORD (real lesson under .60)' if M_['real, as many cells']<.6 else ('PASSED' if sh>=.9 else 'FAILED')+((' FIRMLY' if lo>=.9 else ', NOT FIRM') if sh>=.9 else ''); say(f'WORD D2, {nm}, {c}: {w_}. Share of what (b) brings {sh:.3f} (lower end {lo:.3f}), of ALL real ink {al:.3f} [{qa[c][0]:.3f}, {qa[c][1]:.3f}]')
    lk=np.average([d['Z'][d['a']].mean(0)-d['Z'][d['b']].mean(0) for d in U],axis=0,weights=[d['a'].sum()**.5 for d in U]); lc=np.concatenate([d['P']['calc'] for d in D]).mean(0); lr=np.concatenate([d['P']['range'] for d in D]).mean(0); np.savez(f'{H}/out/LOOKD2_{nm}.npz',real=lk,calc=lc)
    say('look, real / calculated: grey | w3 | w6 | w12 | w24 | like6 | like12'); [say('  ',nm2,' | '.join(' '.join(f'{x:+.2f}' for x in q[6*i:6*i+6]) for i in range(7))) for nm2,q in (('real',lk),('range',lr),('same',lc))]
if __name__=='__main__':
    if not DRY: run('PHerc 0009B',['new0009b','new0009b2'])
    run('PHerc 0841',['new0841a'])
