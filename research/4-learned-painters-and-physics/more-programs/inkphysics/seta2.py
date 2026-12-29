"""seta2.py : seta.py's print once more WITH THE RIGHT SCALE (the checker, 26 Dec 04:01, its own correction): the closed windows' corners and sides are px of the 9.362 um grid, my cells px of the 9.6 um grid; both times H2/H and W2/W of p4build/RESAMPLE_<surface>.json. Both closed sets of Paris 4: SET A (75 windows, LIST_9df.json) and THE BAND (LAYOUT's some unread windows, layout/LIST_5c5.json, which p4s_once.py had taken without the scale). Places only, no label opened; the crops' places are those of out/LIST_5d7.json. -> out/LIST_5d6.md"""
import json,glob,numpy as np; H='LABS/inkphysics'; F={}
for f in glob.glob('LABS/p4build/RESAMPLE_2*.json'): z=json.load(open(f)); F[f.split('_')[-1][:-5]]=(z['H2']/z['H'],z['W2']/z['W'])
A={q:(q.split('_')[1],int(q.split('_')[2])*1152,int(q.split('_')[3])*1152) for q in json.load(open('LABS/checks/work/ext2c/LIST_9df.json'))}; B={k:(v[0],int(v[1]),int(v[2])) for k,v in json.load(open('LABS/layout/LIST_5c5.json'))['shut'].items()}; box=lambda w:(w[0],w[1]*F[w[0]][0],w[2]*F[w[0]][1],1024*F[w[0]][0],1024*F[w[0]][1])
SETS={'set A':{k:box(w) for k,w in A.items()},'the band':{k:box(w) for k,w in B.items()}}; print({k:len(v) for k,v in SETS.items()},'windows in both sets:',len(set(A)&set(B)))
def cut(S,s,y,x,h): return {k.split('_',2)[2]:max(0,min(y+h,b[1]+b[3])-max(y,b[1]))*max(0,min(x+h,b[2]+b[4])-max(x,b[2]))/h/h for k,b in S.items() if b[0]==s and y<b[1]+b[3] and b[1]<y+h and x<b[2]+b[4] and b[2]<x+h}
R=json.load(open(f'{H}/out/LIST_5d7.json')); JU=np.load(f'{H}/big/P4S/JUDGE.npz'); L=['# THE CLOSED WINDOWS OF PARIS 4 AND MY PLACES, printed again with the right scale (26 Dec 2026, code/seta2.py). It replaces LIST_197.md. Names and places only, no letter opened','','Corners and sides of the closed windows are px of the 9.362 um grid; times H2/H and W2/W of p4build/RESAMPLE_<surface>.json they are px of my 9.6 um grid. A crop is 128 px; crop number @ y,x (share in the closed window; window).','']; T={'the test page, crops by lot':'the test page (24 Dec 20:31; judged and taught): IN10.npz, kind lotP4','the test page, crops with ink':'the test page (24 Dec 19:56; judged and taught): IN4.npz, kind real','bare places of the made strokes':'the bare places of the made strokes (no letter): IN4.npz, IN5.npz, kind made'}
for t,v in R.items():
    v=[r for r in v if r[2]<.5]; L+=[f'## {T[t]}: {len(v)} crops']; any_=np.zeros(len(v),bool)
    for n,S in SETS.items():
        q=[(r,cut(S,r[0],r[3],r[4],128)) for r in v]; sh=np.array([sum(c.values()) for _,c in q]); any_|=sh>0; bl={(r[0],r[3]//1024,r[4]//1024) for (r,_),a in zip(q,sh) if a>0}; line=f'{n}: {int((sh>0).sum())} crops touch it, {int((sh>.999).sum())} lie wholly in it, {sh.mean():.3f} of their area, in {len(bl)} blocks'; print(t,'|',line); L+=['',f'**{line}**']; by={}
        for (r,c),a in zip(q,sh):
            if a>0: by.setdefault(r[0],[]).append(f'{r[1]}@{r[3]},{r[4]} ({a:.2f}; {"+".join(c)})')
        L+=[f'- {s}: '+'; '.join(m) for s,m in sorted(by.items())]
    print(t,'| either set:',int(any_.sum()),'crops, clear of both:',int((~any_).sum())); L+=['',f'Either set: {int(any_.sum())}; clear of both: {int((~any_).sum())}.','']
tot=0; I={n:0 for n in SETS}; e=0
for s in F:
    M=JU[s]; Z={n:np.zeros(M.shape,bool) for n in SETS}
    for n,S in SETS.items():
        for b in S.values():
            if b[0]==s: Z[n][int(np.floor(b[1]/16)):int(np.ceil((b[1]+b[3])/16)),int(np.floor(b[2]/16)):int(np.ceil((b[2]+b[4])/16))]=1
        I[n]+=int((M&Z[n]).sum())
    tot+=int(M.sum()); e+=int((M&(Z['set A']|Z['the band'])).sum())
line=f'cells that could count by JUDGE.npz: {tot}; in set A {I["set A"]} ({I["set A"]/tot:.3f}), in the band {I["the band"]} ({I["the band"]/tot:.3f}), in either {e} ({e/tot:.3f})'; print(line); L+=['## the test page (labels opened 24 Dec 16:58:38, counted 17:02) and the development on it (p4_learn.py, p4_try.py, 17:04 to 17:11): '+line+'. Which of its 266 judged tiles those were can only be known with the labels.','','lists14.py, judge14.py, the test page: never run.']; open(f'{H}/out/LIST_5d6.md','w').write('\n'.join(L)+'\n')
