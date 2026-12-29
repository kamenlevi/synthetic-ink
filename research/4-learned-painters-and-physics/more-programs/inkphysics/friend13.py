"""friend13.py look | test : WHAT LIES IN THE 2.4 um SCAN WHERE THE BEST NET SHINES ON BARE PAPYRUS BY ITSELF? A LOOK, no claim (PHerc 0139, open windows, nothing fetched, no net call: answers of this morning, F20A, F20B). Hosts 10, 19, 4 hold loud spots (over even odds on .29, .20, .12 of the square), 89 half-loud ones; quiet ones of the same kind beside them: 47, 91, 9.
For every patch, column by column from the found face (skin11.half): SKIN = mean matter 3 to 12 um under it; BODY = 14 to 25 um under it; LOOSE = matter 6 to 20 um outside it; RELIEF = face less level. Then, by windows the size of the net's sight (Gauss .1 mm): skin and body density, how uneven the skin is (waves under .16 mm), relief, stripes, loose matter, likeness of skin and body. Loud px (answer over 0) against quiet px (under -1) of the same patch; and the same ruler on real ink: inked against bare px of the inked patches that are still on the disk.
-> out/FRIEND13.json, out/view_friend13.png (skin, body, relief, coarse, the net's answer)"""
import sys,os,json; mode=sys.argv[1] if len(sys.argv)>1 else 'test'; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,forms10 as X,form3 as F,form4 as A,patch as P,mach as M,skin11 as S; from scipy import ndimage as ndi; from PIL import Image,ImageDraw
H=F.H; f4=np.float32; gs=ndi.gaussian_filter; say=F.say; PX,LP=X.PX,X.LP; LOUD=(10,19,4,89); QUIET=(47,91,9); NAMES=('skin','body','uneven','relief','stripes','loose','likeness')
def fields(p):
    """maps on the 4.8 um grid: skin, body, loose matter, relief, known"""
    z=np.arange(p.R.shape[0],dtype=f4)[:,None,None]; u=(p.f[None]-z)*PX; m=lambda a,b:(p.R*((u>=a)&(u<b))).sum(0)/np.maximum(((u>=a)&(u<b)).sum(0),1); return m(3,12),m(14,25),m(-20,-6)-X.AIR,p.rel*PX,p.ok
def numbers(p):
    """seven numbers at every place, each an average over the net's sight (Gauss .1 mm, known columns only)"""
    s,b,l,r,ok=fields(p); k=ok.astype(f4); w=gs(k,100/LP)+1e-3; av=lambda a:gs(a*k,100/LP)/w; hp=lambda a:np.where(ok,a-gs(a*k,40/LP)/(gs(k,40/LP)+1e-3),0.); hs,hb,hr=hp(s),hp(b),hp(r); gy,gx=np.gradient(gs(hs,8/LP)); return dict(skin=av(s),body=av(b),uneven=np.sqrt(av(hs**2)),relief=np.sqrt(av(hr**2)),stripes=(av(gy**2)-av(gx**2))/(av(gy**2)+av(gx**2)+1e-3),loose=av(l),likeness=av(hs*hb)/np.sqrt(av(hs**2)*av(hb**2)+1e-3)),w>.7
def onfine(p,m176): return p.mask(m176)
def answers():
    O={}
    for q in 'AB':
        k=np.load(f'{H}/big/F20{q}_AT.npz')['k']; a=np.load(f'{H}/big/F20{q}_ANE.npz')['p']
        for x in np.flatnonzero(k[:,3]==-1): O.setdefault(int(k[x,1]),A.lo(a[x]))
    return O
def cmp(n,a,b,good): a,b=a&good,b&good; return {k:(float(n[k][a].mean()-n[k][b].mean()),float(n[k][b].mean()),float(n[k][b].std())) for k in NAMES} if a.sum()>300 and b.sum()>300 else None
def look():
    LB=json.load(open(f'{H}/out/BARE92.json')); an=answers(); R=dict(loud={},ink={},quiet={}); T=230; rows=[]; Q=S.old_places(); big=lambda a,lo,hi:np.asarray(Image.fromarray(np.clip((a-lo)/(hi-lo)*255,0,255).astype(np.uint8)).resize((T,T),Image.BICUBIC))
    for j in LOUD+QUIET:
        p=S.Patch(LB[j]); m=np.full((176,176),-9.,f4); m[40:136,40:136]=an[j]; g=onfine(p,m); n,good=numbers(p); sq=onfine(p,np.pad(np.ones((96,96)),40)>0)
        if j in LOUD: R['loud'][j]=cmp(n,g>(0 if j!=89 else -.6),(g<-1)&sq,good)
        else: R['quiet'][j]={k:float(n[k][sq&good].mean()) for k in NAMES}
        s,b,l,r,ok=fields(p); med=np.median(s[ok]); c=p.C[7:9].mean(0); c=c-gs(c,20); y0,y1,x0,x1=(lambda q:(q[0].min(),q[0].max()+1,q[1].min(),q[1].max()+1))(np.nonzero(sq)); cut=lambda a:a[y0:y1,x0:x1]; rows.append((f'host {j} '+('LOUD' if j in LOUD else 'quiet'),[big(cut(gs(np.where(ok,s,med),6/LP)),med-25,med+25),big(cut(gs(np.where(ok,b,np.median(b[ok])),6/LP)),np.median(b[ok])-25,np.median(b[ok])+25),big(cut(r),-20,20),big(c[40:136,40:136],-38,38),big(an[j],-3.,3.)],np.asarray(Image.fromarray((an[j]>0).astype(np.uint8)*255).resize((T,T)))>127)); say(f'host {j} done')
    for l in Q:
        if not os.path.exists(M.pf(l)): continue
        p=S.Patch(l); m1=S.outline(l); lab=np.pad(np.asarray(P.label(l[5],l[6])),24,constant_values=255)[l[3]:l[3]+176,l[4]:l[4]+176]; i=onfine(p,F.er(m1)); b=onfine(p,(lab==0)&~ndi.binary_dilation(m1,iterations=6)); n,good=numbers(p); R['ink'][f'{l[5]}_{l[6]}']=cmp(n,i,b,good); say(f'ink {l[5]}_{l[6]} done')
    json.dump(R,open(f'{H}/out/FRIEND13.json','w')); ink=[v for v in R['ink'].values() if v]; say(f'real ink against bare papyrus of the same patch, {len(ink)} patches; loud spots against quiet px of the same bare patch:'); d={k:np.array([v[k][0] for v in ink]) for k in NAMES}
    for k in NAMES: say(f'  {k:9s} ink {d[k].mean():+7.2f} +-{d[k].std(ddof=1)/len(ink)**.5:.2f} | '+'  '.join(f'host {j} {v[k][0]:+7.2f}' for j,v in R['loud'].items() if v)+f'   (bare level {np.mean([v[k][1] for v in ink]):.2f})')
    im=Image.new('RGB',(5*(T+6),len(rows)*(T+22)+18),(16,16,16)); dr=ImageDraw.Draw(im); [dr.text((c*(T+6)+4,2),t,fill=(200,200,200)) for c,t in enumerate(('fine scan: skin 3-12 um under the face','fine scan: 14-25 um under it','height of the face','coarse scan at the face',"the net's answer (orange: over even odds)"))]
    for q,(t,ims,e) in enumerate(rows):
        ed=e^ndi.binary_erosion(e,iterations=2)
        for c,a in enumerate(ims): a=np.stack([a]*3,-1).copy(); a[ed]=(255,140,0); im.paste(Image.fromarray(a),(c*(T+6),18+q*(T+22)+16))
        dr.text((4,18+q*(T+22)+1),t,fill=(120,255,120))
    im.save(f'{H}/out/view_friend13.png'); say(str(im.size))
def test():
    ok=lambda t,c:say(('PASS ' if c else 'FAIL ')+t); n=200; r=np.random.default_rng(2); y,x=np.indices((n,n)); z=np.arange(90)[:,None,None]; f=(60+2*np.sin(2*np.pi*y/12.)+gs(r.standard_normal((n,n)),2)).astype(f4); R=np.where((z<f[None])&(z>12),100+gs(r.standard_normal((90,n,n)),(1,2,2))*50,37.).astype(f4); ink=(z<f[None])&(z>=f[None]-5)&(x>=100)[None]; R=np.where(ink,.4*R+.6*100+8,R).astype(f4); p=S.Patch.__new__(S.Patch); p.set(R,f); nb,good=numbers(p); c=cmp(nb,(x>130),(x<70),good); ok(f'a denser, smoother skin on one half is found: skin {c["skin"][0]:+.1f} (put in +8), uneven {c["uneven"][0]:+.1f}, body {c["body"][0]:+.1f}, relief {c["relief"][0]:+.1f}',5<c['skin'][0]<11 and c['uneven'][0]<-1 and abs(c['body'][0])<3 and abs(c['relief'][0])<1.); a=answers(); ok(f'answers for {len(a)} hosts, the loud ones over 0',len(a)==18 and all((a[j]>0).mean()>.1 for j in (10,19,4)) and all((a[j]>0).mean()==0 for j in QUIET))
if __name__=='__main__': dict(look=look,test=test)[mode]()
