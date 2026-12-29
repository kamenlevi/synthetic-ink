D='LABS/sameink/ink211/'; s=open(D+'lay9.py').read()
def once(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a[:100]); s=s.replace(a,b)
s=s.replace('"""lay9.py : as lay8,','"""lay11.py : as lay9, with (1) GROUND=PLACE_A: the strokes lie on the bare papyrus of the teaching place itself (ground_PLACE_A.py), never where their main piece comes from; (2) kind tri: the outline is cut into three parts of like size, each filled from OTHER pieces, the whole then bent along a field drawn by lot: no piece gives much more than a third, no column stays where a scan has it.\nlay9.py : as lay8,',1)
i=s.rindex("def make(kind,tag"); h,t=s[:i],s[i:]
def tone(a,b,n=1):
    global t
    assert t.count(a)==n,(t.count(a),a[:100]); t=t.replace(a,b)
h+='''GR=os.environ.get('GROUND','')
def place_c(gr,j):
    if 'w' not in gr: t,y,x=int(gr['tile'][j]),int(gr['y'][j]),int(gr['x'][j]); s=np.s_[y:y+160,x:x+160]; return gr['V'][t][:,y:y+160,x:x+160],gr['f'][t][s],gr['ok'][t][s]
    w,y,x=int(gr['w'][j]),int(gr['y'][j]),int(gr['x'][j]); s=np.s_[y:y+160,x:x+160]; return np.asarray(gr['V'][w][:,y:y+160,x:x+160]),gr['f'][w][s],gr['ok'][w][s]
L.place=place_c; M5.L.place=place_c
def thirds(m,r,n=3):
    """m cut into n parts of like size"""
    p=np.argwhere(m).astype(f4); c=p[r.choice(len(p),n,False)]
    for _ in range(8): a=((p[:,None]-c[None])**2).sum(2).argmin(1); c=np.stack([p[a==k].mean(0) if (a==k).any() else p[int(r.integers(len(p)))] for k in range(n)])
    y,x=np.indices(m.shape); return ((np.stack([y,x],-1)[:,:,None]-c[None,None])**2).sum(3).argmin(2)
'''
tone("z=np.load(B+'GROUND3.npz'); g={k:z[k] for k in z.files}; g['q4']=np.load(B+'GROUND4.npz')['q4'];","z=np.load(B+(f'GROUND_{GR}.npz' if GR else 'GROUND3.npz')); g={k:z[k] for k in z.files}\n    if GR: pk=GR.partition('_')[0]; g['V']=np.load(E0+pk+'/v.npy',mmap_mode='r'); LB=np.load(E0+pk+'/b0.npy',mmap_mode='r')\n    else: g['q4']=np.load(B+'GROUND4.npz')['q4']\n   ")
tone("O={k:[] for k in ('real','ours','twin','none')}","O={k:[] for k in ('real','ours','twin','none','lab')}")
tone("Ij=((su(R)&m)|(er(R)&~m))&full;","Ij=((su(R)&m)|(er(R)&~m))&full; ar=thirds(m,r) if kind=='tri' else None; Ij=Ij&(ar==0) if kind=='tri' else Ij;")
a="            while (core&~got).sum()>.03*core.sum() and n<7:"
tone(a,"""            for k3 in ((1,2) if kind=='tri' else ()):
                for _ in range(3):
                    left=core&~got&(ar==k3)
                    if left.sum()<.12*(core&(ar==k3)).sum() or left.sum()<60: break
                    cb=cover_by(D,left,[b for b in D.who if pc[b] not in ps and D.z['par'][b]*D.z['par'][j]>-.02],E,r,.3)
                    if not cb: break
                    _,cc,b,v,dy2,dx2=cb[int(r.integers(min(4,len(cb))))]; A,ok,I2=frame(D,j,b,v,dy2,dx2,ff,lv,E,m.shape,m); g2=I2&want&dil(ar==k3,5)
                    if (g2&~got).sum()<50: break
                    T,got=sew(T,got,A,g2,ff); ps.add(pc[b]); src.append(f'{b}.{v}'); n+=1
"""+a)
tone("if kind=='bent': T=bent(T,got,ff,m&got,r); src.append('bent')","if kind in ('bent','tri'): T=bent(T,got,ff,m&got,r); src.append('bent')")
# never on the block the main piece comes from; under the stroke only what the packs call bare
tone("i=L.host(g,q,used,r,q4=q4); P0,ff,ok=PREP(g,i,j,D); t=0","home_=() if not GR else [int(k) for k in np.unique(g['tile'][(g['w']==int(wn[1]))&(np.abs(g['y']-int(wn[2]))<170)&(np.abs(g['x']-int(wn[3]))<170)])]; labh=lambda i:np.asarray(LB[int(g['w'][i])][int(g['y'][i]):int(g['y'][i])+160,int(g['x'][i]):int(g['x'][i])+160]) if GR else np.zeros(m.shape,np.uint8); fits=lambda i:(labh(i)[me]==0).mean()>.93; i=L.host(g,q,used,r,skip=home_,q4=q4); t=0\n        while not fits(i) and t<25: i=L.host(g,q,used,r,best=12,skip=home_,q4=q4); t+=1\n        if not fits(i): continue\n        P0,ff,ok=PREP(g,i,j,D); t=0")
tone("while (P0 is None or not (ok|~near).all()) and t<10: i=L.host(g,q,used,r,best=20,q4=q4); P0,ff,ok=PREP(g,i,j,D); t+=1","while (P0 is None or not (ok|~near).all() or not fits(i)) and t<12: i=L.host(g,q,used,r,best=20,skip=home_,q4=q4); P0,ff,ok=PREP(g,i,j,D); t+=1")
tone("if P0 is None or not (ok|~near).all(): continue","if P0 is None or not (ok|~near).all() or not fits(i): continue")
tone("M.append(mm(m)); M0.append(","O['lab'].append(mm(labh(i)).astype(np.uint8)); M.append(mm(m)); M0.append(")
s=h+t; open(D+'lay11.py','w').write(s); import ast; ast.parse(s)
p=open(D+'pack211b.py').read(); a="y=np.where(di>=2,1,np.where(do<=ring,255,0));"; assert p.count(a)==1
p=p.replace(a,"y=np.where(di>=2,1,np.where(do<=ring,255,np.where(z['lab'][k]==0,0,255) if 'lab' in z.files else 0));"); open(D+'pack211b.py','w').write(p); ast.parse(p); print('both read')
