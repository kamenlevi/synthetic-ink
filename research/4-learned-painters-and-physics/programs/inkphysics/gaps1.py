"""
An END = an end of an outline's middle line whose last stretch (as long as the stroke is wide, at least .22 mm) runs without a fork; its direction from that stretch; its tip half a width further out.
A GAP = two ends that face each other: tips .22 to .60 mm apart, each end's direction within 25 degrees of the line between the tips, widths within a factor 1.6 and .13 to .65 mm, no ink drawn in the corridor between them (at most 2 % of a band .7 of a width wide), and NOT running with the line of writing (35 degrees or more off it), for there the crossbars of neighbouring letters face each other with no pen between.
LUCK: the same search after every outline has been slid by its own lot (2 to 5 mm): how many facing pairs arise by chance.
CONTROLS from the same drawings: CUT = a pretend gap (.35 mm) in the middle of an unbroken straight stretch of 1.3 mm or more; END = the place just beyond a true end (tip + .05 to .40 mm along its direction) with nothing drawn within .7 mm ahead. Not running with the line of writing either.
-> out/GAPS.json"""
import sys,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np; from scipy import ndimage as ndi
H='LABS/inkphysics'; A='DISK/Prizes/atra9'; PX=9.362e-3; mm=lambda v:v/PX; E8=np.ones((3,3),int); NB=[(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]
def thin(m):
    """Zhang and Suen's thinning"""
    m=np.pad(m.astype(np.uint8),1)
    while True:
        ch=False
        for st in (0,1):
            P=[np.roll(np.roll(m,-dy,0),-dx,1) for dy,dx in NB]; B=sum(p.astype(np.int8) for p in P); T=sum(((P[k]==0)&(P[(k+1)%8]==1)).astype(np.int8) for k in range(8)); p2,p4,p6,p8=P[0],P[2],P[4],P[6]; c=(p2*p4*p6==0)&(p4*p6*p8==0) if st==0 else (p2*p4*p8==0)&(p2*p6*p8==0); d=(m==1)&(B>=2)&(B<=6)&(T==1)&c
            if d.any(): m[d]=0; ch=True
        if not ch: return m[1:-1,1:-1].astype(bool)
def ends(ink):
    """ink [1024,1024] bool at full px -> list of ends dict(tip, dir, w, comp) in full px; straight stretches for CUT"""
    q=ndi.gaussian_filter(ink.reshape(512,2,512,2).mean((1,3)).astype(np.float32),1.6)>.5; l,n=ndi.label(q,E8)
    if not n: return [],[],l
    sz=np.bincount(l.ravel()); q&=sz[l]>=40; l=np.where(q,l,0); dt=ndi.distance_transform_edt(q); s=thin(q); nb=ndi.convolve(s.astype(int),E8,mode='constant')-1; ys,xs=np.nonzero(s&(nb==1)); out=[];st=[]
    for y,x in zip(ys,xs):
        path=[(y,x)]; seen={(y,x)}
        while len(path)<140:
            y0,x0=path[-1]; c=[(y0+a,x0+b) for a,b in NB if 0<=y0+a<512 and 0<=x0+b<512 and s[y0+a,x0+b] and (y0+a,x0+b) not in seen]
            if not c: break
            if len(c)>1 and len(path)>3:          # a true fork, not a corner of the same line
                if len({(a,b) for a,b in c})>1 and nb[y0,x0]>2: break
            c.sort(key=lambda t:abs(t[0]-y0)+abs(t[1]-x0)); path.append(c[0]); seen.update(c)
        p=np.array(path,float); w=2*float(np.median(dt[tuple(np.array(path[4:16] or path).T.astype(int))])); L=int(max(w,mm(.22)/2))
        if len(p)<L or not mm(.13)/2<=w<=mm(.65)/2: continue
        d=p[0]-p[:L][-1]; d/=np.hypot(*d)+1e-9; tip=p[0]+d*dt[y,x]; out.append(dict(tip=(2*tip+.5).tolist(),dir=d.tolist(),w=2*w,comp=int(l[y,x]),len=2*len(p)))
        k=int(mm(1.3)/2)
        if len(p)>=k:
            a=p[:k]; c=a.mean(0); v=a[0]-a[-1]; v/=np.hypot(*v); off=np.abs((a-c)@np.array([-v[1],v[0]])).max()
            if off<=.25*w: st.append(dict(mid=(2*c+.5).tolist(),dir=v.tolist(),w=2*w))
    return out,st,l
def band(shape,a,b,w):
    """mask of the corridor from a to b (px, y x), w px wide"""
    y,x=np.indices(shape); d=np.subtract(b,a); L=np.hypot(*d); u=d/L; t=(y-a[0])*u[0]+(x-a[1])*u[1]; s=(y-a[0])*-u[1]+(x-a[1])*u[0]; return (t>=0)&(t<=L)&(np.abs(s)<=w/2)
def off_line(v): return abs(np.degrees(np.arctan2(abs(v[0]),abs(v[1]))))>=35          # x runs with the line of writing
def pairs(E,ink=None):
    c=[]
    for i in range(len(E)):
        for j in range(i+1,len(E)):
            a,b=np.array(E[i]['tip']),np.array(E[j]['tip']); v=b-a; g=np.hypot(*v)
            if not mm(.22)<=g<=mm(.60): continue
            u=v/g; ca,cb=np.dot(E[i]['dir'],u),np.dot(E[j]['dir'],-u); wr=E[i]['w']/E[j]['w']
            if min(ca,cb)<np.cos(np.radians(25)) or not 1/1.6<=wr<=1.6 or not off_line(u): continue
            c.append((g,i,j))
    used=set(); out=[]
    for g,i,j in sorted(c):
        if i in used or j in used: continue
        a,b=E[i]['tip'],E[j]['tip']; w=(E[i]['w']+E[j]['w'])/2
        if ink is not None and ink[band(ink.shape,a,b,.7*w)].mean()>.02: continue
        used|={i,j}; out.append(dict(a=a,b=b,w=w,g=g*PX))
    return out
def beyond(E,ink):
    o=[]
    for e in E:
        t,d=np.array(e['tip']),np.array(e['dir']); a,b=t+d*mm(.05),t+d*mm(.40)
        if off_line(d) and (b>40).all() and (b<984).all() and not ink[band(ink.shape,t+d*2,t+d*mm(.70),1.6*e['w'])].any(): o.append(dict(a=a.tolist(),b=b.tolist(),w=e['w']))
    return o
if __name__=='__main__':
    if sys.argv[1]=='test':
        m=np.zeros((1024,1024),bool)
        def line(a,b,w): m[band(m.shape,a,b,w)]=True
        line((200,200),(320,210),34); line((360,213),(480,222),34); line((600,300),(600,420),34); line((600,460),(600,580),34); line((700,700),(880,700),30); line((200,600),(330,600),30); line((360,680),(480,690),30); E_,st,_=ends(m); g=pairs(E_,m); print('ends',len(E_),'(12 drawn, 10 count with their stretch) | gaps',[(np.round(x['a']).tolist(),np.round(x['b']).tolist(),round(x['g'],2),round(x['w'])) for x in g],'must be ONE, at (320,210) to (360,213): .37 mm; the level pair must be refused | straight',len(st),'| beyond ends',len(beyond(E_,m))); sys.exit()
    import rd; t=time.time(); O=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); U=json.load(open(f'{H}/out/UP_LIST.json')); shut={q[0] for q in json.load(open(f'{H}/out/LISTNN.json'))}; r=np.random.default_rng(35); G=[];K=[];B=[]; luck=0; ne=0; nw=0; ink_mm=0; ang=np.zeros(9,int); WD=json.load(open(f'{H}/out/WIND.json'))
    J=[('y',i) for i in range(len(O))]+[('u',i) for i in range(len(U)) if U[i][0] not in shut]
    for n,(k,i) in enumerate(J):
        lab=rd.win(f'{A}/y139{O[i][5]}/b0.npy',O[i][6]) if k=='y' else rd.win(f'{A}/new139up/b0.npy',U[i][0]); lab=np.asarray(lab); ink=lab==1; seg=O[i][0] if k=='y' else U[i][1]; at=(O[i][3],O[i][4]) if k=='y' else (U[i][3],U[i][4])
        if ink.sum()<400: continue
        E_,st,l=ends(ink); ne+=len(E_); nw+=1; tag=dict(set=k,i=i,seg=seg,at=[int(v) for v in at],wind=WD[seg])
        for x in pairs(E_,ink): x['bare']=float((lab[band(ink.shape,x['a'],x['b'],.7*x['w'])]==0).mean()); v=np.subtract(x['b'],x['a']); G.append(dict(tag,**x)); ang[int(np.degrees(np.arctan2(abs(v[0]),abs(v[1])))//10)%9]+=1
        for x in st:
            v,c=np.array(x['dir']),np.array(x['mid'])
            if off_line(v): a,b=c-v*mm(.175),c+v*mm(.175); K.append(dict(tag,a=a.tolist(),b=b.tolist(),w=x['w']))
        B+=[dict(tag,**x) for x in beyond(E_,ink)]
        for rep in range(5):          # chance: every outline slid by its own lot
            sh={c:r.uniform(mm(2),mm(5),2)*r.choice([-1,1],2) for c in {e['comp'] for e in E_}}; luck+=len(pairs([dict(e,tip=((np.array(e['tip'])+sh[e['comp']])%1024).tolist()) for e in E_]))
        if n%60==0: print(n,'of',len(J),len(G),'gaps',f'{time.time()-t:.0f}s',flush=True)
    json.dump(dict(gaps=G,cuts=K,ends=B,luck=luck/5),open(f'{H}/out/GAPS.json','w')); L=np.array([g['g'] for g in G]); print(f'{nw} windows with ink, {ne} ends; GAPS {len(G)} on {len({g["seg"] for g in G})} sheets, {len({g["wind"] for g in G})} windings; by chance {luck/5:.1f}; lengths mm {np.percentile(L,(10,50,90)).round(2).tolist() if len(L) else None}; drawn as bare in the gap (share) median {np.median([g["bare"] for g in G]) if G else None}; angle to the line of writing, by tens of degrees {ang.tolist()}; pretend gaps possible {len(K)}; places beyond true ends {len(B)}  {time.time()-t:.0f}s')
