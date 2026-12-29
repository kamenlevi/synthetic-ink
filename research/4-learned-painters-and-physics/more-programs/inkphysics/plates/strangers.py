"""strangers.py: does the plates' maker behave on papyrus of ANOTHER roll? PHerc 0841 and 0009B (open packs new0841a, new0009b; nothing is shut there, the judge 26 Dec 07:57). (1) the greys of a roll by one ruler: 0139 (open windows), 0841, 0009B; (2) real ink's seven marks on each roll in its own greys brought to 0139's; (3) plates and twins laid on bare places there, the same marks. No net."""
import sys,time,json; sys.path[:0]=['LABS/inkphysics/plates','LABS/inkphysics/code']; sys.argv=['x','none']; import numpy as np,plates_new as Q; Q.MID=7.5
import sheet21 as S,choose10 as C0,form3 as F; from scipy import ndimage as ndi; A=C0.A
H=F.H; Ms,_,big=C0.outlines(); R=S.real(); KEYS=S.KEYS; TOL=S.TOL(R); T=time.time(); say=lambda *a:print(*a,flush=True); AT='DISK/Prizes/atra9'; r=np.random.default_rng(27)
W,v=F.windows(); pick=r.permutation(len(W))[:16]; g0=Q.numbers([v[W[i][5]][W[i][6]] for i in pick],160,0,7.5); GR={'0139':g0}; PK={'0841':'new0841a','0009B':'new0009b'}; VV={k:np.load(f'{AT}/{p}/v.npy',mmap_mode='r') for k,p in PK.items()}; LL={k:np.load(f'{AT}/{p}/b0.npy',mmap_mode='r') for k,p in PK.items()}
for k in PK: GR[k]=Q.numbers([VV[k][i] for i in r.permutation(len(VV[k]))[:16]],160,1,7.5)
say('greys (air, papyrus) by one ruler: '+', '.join(f'{k} {a:.0f} {b:.0f}' for k,(a,b) in GR.items())+'; contrast against 0139: '+', '.join(f'{k} {(b-a)/(g0[1]-g0[0]):.2f}' for k,(a,b) in GR.items()),f'{time.time()-T:.0f}s'); Q.GREY0=g0; json.dump(dict(grey0=g0,greys=GR),open(f'{H}/plates/GREYS.json','w'))
def own(V,g): c=(g0[1]-g0[0])/(g[1]-g[0]); return np.where(V>0,np.clip(np.rint((V.astype(np.float32)-g[0])*c+g0[0]),1,255),0).astype(np.uint8)
off=lambda m,R=R:{k:(m[k]-R[k][0])/TOL[k] for k in KEYS}; show=lambda m:' '.join(f'{k} {m[k]:+.2f}' for k in KEYS)
for k in PK:
    g=GR[k]; V_,L_=VV[k],LL[k]; IN=[];BA=[];ka=[];kb=[]
    for i in r.permutation(len(V_))[:20]:
        L=np.asarray(L_[i]); J1=L==1; b_,y,x=max(((J1[y:y+512,x:x+512].mean(),y,x) for y in (0,256,512) for x in (0,256,512)))
        if b_<.05: continue
        V=own(np.asarray(V_[i][:,y:y+512,x:x+512]),g); l=L[y:y+512,x:x+512]; hole=V.min(0)==0; _,gd,p,s,_=F.flat(V); far=ndi.distance_transform_edt(~J1)[y:y+512,x:x+512]>=8; J=l==1; E=F.er(J)&~hole; mi=E&gd
        if E.sum()<4000 or mi.sum()<1000: continue
        b=np.zeros(10); n=0; nb=db=0
        for sft in ((128,0),(0,128),(256,128),(128,256)):
            m0=np.roll(E,sft,(0,1))&(l==0)&far&~hole; m=m0&gd
            if m0.sum()>2000 and m.sum()>500: b+=C0.sums(F.step(p,np.roll(J,sft,(0,1)),m),s,m); n+=1; nb+=m.sum(); db+=m0.sum()
        if n and nb/db>=.6: a=C0.sums(F.step(p,J,mi),s,mi); IN.append(a/a[0]); BA.append(b/b[0]); ka.append(mi.sum()/E.sum()); kb.append(nb/db)
        if len(IN)>=8: break
    m=dict(C0.marks(sum(IN),sum(BA)),kept=float(np.mean(ka)/np.mean(kb))) if IN else None; say(f'{k}: REAL INK, {len(IN)} pieces: '+(show(m) if m else 'none')+f'  {time.time()-T:.0f}s')
FM=None
for k in PK:
    g=GR[k]; V_,L_=VV[k],LL[k]
    S0=[];K0=[];SS=dict(ink=[],twin=[]); lay_=0; no=0; tt=0; out=0; faces=[]
    for i in r.permutation(len(V_)):
        if len(S0)>=12: break
        L=np.asarray(L_[i])!=0; c=np.pad(np.cumsum(np.cumsum(L.astype(np.int32),0),1),((1,0),(1,0))); y,x=np.nonzero((c[160:,160:]-c[:-160,160:]-c[160:,:-160]+c[:-160,:-160])==0)
        if not len(y): continue
        q=int(r.integers(len(y))); V=np.asarray(V_[i][:,y[q]:y[q]+160,x[q]:x[q]+160]).copy(); J=Ms[int(r.choice(big))]; X=own(V,g); f0=F.flat(X); I=F.er(J&A.BOX&f0[1])
        if (V==0).any() or I.sum()<400: continue
        sd=int(r.integers(2**31)); t=time.time(); B=Q.ground(V,g,7.5); a_=[Q.lay(V,J,1.,np.random.default_rng(sd),tw,g,7.5,B,FM) for tw in (False,True)]; tt+=time.time()-t
        if not a_[0][1].any(): no+=1; continue
        far=~ndi.binary_dilation(J,iterations=10); out+=int(sum((z[0]!=V)[:,far].sum() for z in a_)); faces.append(float(np.median(B['fs'][J]))); E=F.er(J&A.BOX); s0=C0.sums(F.step(f0[2],J,I),f0[3],I); S0.append(s0/s0[0]); K0.append((E&f0[1]).sum()/E.sum())
        for n_,z in zip(('ink','twin'),a_): f=F.flat(own(z[0],g)); u=I&f[1]; a=C0.sums(F.step(f[2],J,u),f[3],u); SS[n_].append((a/a[0],(E&f[1]).sum()/E.sum()))
    say(f'{k}: laid on {len(S0)} bare places, refused {no}; faces at layers {np.percentile(faces,(0,50,100)).round(1)}; {tt/max(len(S0)+no,1):.1f}s for a stroke and its twin; px changed 10 px beside: {out}')
    for n_,z in SS.items(): m=dict(C0.marks(sum(x[0] for x in z),sum(S0)),kept=float(np.mean([x[1] for x in z])/np.mean(K0))); say(f'   {n_:5s} {show(m)}   farthest from 0139\'s real ink {max(abs(q) for q in off(m).values()):.2f} allowed widths  {time.time()-T:.0f}s')
