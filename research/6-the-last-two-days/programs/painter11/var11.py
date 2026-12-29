"""var11.py TAG PART,PART.. ROLLS (env MARG BEYOND STRENGTH DIAL OWN REACH NL LR) : one version of the painter on the places prepared once (setup11.py): the same strokes, outlines and papyrus for all versions; our paint and the same painter fed with bare papyrus's statistics"""
import sys,os,time; a_=sys.argv; sys.argv=['x']; sys.path[:0]=['LABS/painter11']; import paint11 as PA,numpy as np,cv2; e=os.environ.get; O='DISK/Prizes/SAMEINK/B139T/'; tag,parts,rolls=a_[1],a_[2].split(','),None if a_[3]=='all' else a_[3].split(','); MARG,BEY,STR,DIAL,OWN,NL,LR=int(e('MARG',0)),float(e('BEYOND',0)),float(e('STRENGTH',0)),float(e('DIAL',1)),int(e('OWN',0)),int(e('NL',0)),float(e('LR',.12)); REACH=tuple(float(q) for q in e('REACH','2,12').split(',')); ST=PA.Styles(rolls); orig=np.load(O+'orig.npy'); t0=time.time(); lo=[]
if NL:
    import shape11 as SHP,glob; OD=SHP.Order(); Z_=[np.load(f) for f in sorted(glob.glob(PA.ST+'order_0139_[0-9].npz'))]; DO=[OD.t.from_numpy(((lambda m:m[0]-m[1])(sum(z[f's{q}'] for z in Z_)/sum(int(z['n']) for z in Z_))).astype(np.float32)) for q in SHP.SC]
def ordered(st,m,r,bare):
    T=PA.pattern(st,r,MARG); w=st['who']; A=[OD.wanted(ST,int(w[0]),bare)]+([OD.wanted(ST,int(w[1]),bare)] if len(w)>1 else []); u=[w[2],1-w[2]] if len(w)>1 else [1.]; want=[sum(q*a[0][k] for q,a in zip(u,A)) for k in range(len(A[0][0]))]; sdv=sum(q*a[1] for q,a in zip(u,A)); want=[w_+(DIAL-1)*d_ for w_,d_ in zip(want,DO)] if (not bare and DIAL!=1) else want; b=cv2.dilate(m.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29)))>0; yy,xx=np.nonzero(b); y0,y1,x0,x1=max(0,yy.min()-8),min(160,yy.max()+9),max(0,xx.min()-8),min(160,xx.max()+9); c=T[:,y0:y1,x0:x1]; c2,f,l=OD.draw(c/c.std(),want,NL,LR); T=T.copy(); T[:,y0:y1,x0:x1]=c2*sdv; lo.append((f,l)); return T
for p in parts:
    z=np.load(f'DISK/Prizes/PAINTER11/place_1_{p}.npz'); W={k:[] for k in ('ours','twin','keep')}; src=[]
    for n in range(len(z['j'])):
        j=int(z['j'][n]); r=np.random.default_rng([1,7,j]); s1,s0=ST.draw(r,False,BEY,STR,DIAL),ST.draw(r,True)
        if OWN:
            k=np.flatnonzero(ST.z['row']==orig[j])
            if not len(k): continue
            s1=ST.one(int(k[0]))
        P0,ff,m,ok=z['P0'][n].astype(np.float32),z['ff'][n],z['m'][n],z['ok'][n]
        if int(e('REL',0)): s1,s0=ST.draw_rel(r,P0,ff,ok,'0139',DIAL,STR)
        if int(e('DELTA',0)): be=float(e('BETA',0)); q=[PA.paint_delta(P0,ff,m,ok,s1,s0['S'],r,be,REACH),PA.paint_delta(P0,ff,m,ok,s0,s0['S'],r,be,REACH)]
        else: q=[PA.paint(P0,ff,m,z['lv'][n],z['E'][n],st,r,MARG,REACH,ordered(st,m,r,b) if NL else None) for st,b in ((s1,False),(s0,True))]
        for k,V in zip(('ours','twin'),q): W[k].append(np.where(ok[None],np.clip(np.rint(V),1,255),0)[:16,16:144,16:144].astype(np.uint8))
        W['keep'].append(n); src.append(str(s1['who']))
    k=np.array(W['keep']); np.savez(f'{O}{tag}_{p}.npz',ours=np.stack(W['ours']),twin=np.stack(W['twin']),real=z['real'][k],none=z['none'][k],mask=z['m'][k][:,16:144,16:144],mask0=z['mask0'][k],info=np.stack([z['j'][k],z['host'][k],z['host'][k]],1),piece=z['piece'][k],sources=np.array(src)); print(tag,p,len(k),'strokes',round(time.time()-t0),'s',f'| order off by {np.mean([a for a,_ in lo]):.2f} before, {np.mean([b for _,b in lo]):.2f} after' if lo else '',flush=True)
