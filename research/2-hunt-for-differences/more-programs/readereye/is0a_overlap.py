import sys, json, numpy as np
N='LABS/first_painters/code/proxy4/next'; sys.path.insert(0,N); import read_mix as R
assert R.md5(R.__file__)=='cd485b4b9b53474a4087fa1fd618e2bb'
S='LABS/first_painters/data'
R.CELL='0A'; P,L,C=R.letters(f'{S}/cgen5/pack',f'{S}/a3speed/kit_real_v3/SPLIT3.json','LABS/tiny/TINY_SHARES.json',False)
print('0A used',len(L),C)
A={(e['w'],e['own']):e for e in L}
z=np.load('LABS/tratio2/out/TR2_LETTERS_i.npz',allow_pickle=True)
zi=np.load('LABS/hug/out/HUG_ITEMS.npz')
print('TR2 i letters',len(z['w']), 'keys', list(z.keys()))
inA=[(int(z['w'][q]),tuple(int(v) for v in z['own'][q])) in A for q in range(len(z['w']))]
print('TR2(i) letters found in 0A route-B letters (same window+own):',sum(inA),'of',len(inA))
nearsame=0
for q in range(len(z['w'])):
    k=(int(z['w'][q]),tuple(int(v) for v in z['own'][q]))
    if k in A:
        n1=[tuple(int(v) for v in p) for p in z['near'][q] if p[0]>=0]; n2=[tuple(map(int,p)) for p in A[k]['near']]
        nearsame+= n1==n2
print('  with identical NEAR lists:',nearsame)
use=zi['use'].astype(bool); rok=zi['rok'].astype(bool); ix=zi['ix']
hp=set(zi['place'][use]); print('HUG hosts use',use.sum(),'places',len(hp),'use&rok',(use&rok).sum())
hk=[(int(z['w'][ix[i]]),tuple(int(v) for v in z['own'][ix[i]])) for i in np.flatnonzero(use)]
print('HUG usable hosts in 0A letters:',sum(k in A for k in hk),'of',len(hk))
ap={}
for e in L: ap.setdefault(e['place'],[e['scroll'],0])[1]+=1
print('0A places',len(ap),'; HUG places within 0A places:',len(hp & set(ap)))
from collections import Counter
print('0A places not in HUG by scroll:',Counter(ap[p][0] for p in ap if p not in hp))
print('0A letters on places not in HUG, by scroll:',Counter(ap[p][0] for p in ap for _ in range(ap[p][1]) if p not in hp))
sys.path[:0]=['LABS/tratio','LABS/efree']
import efree as E
SP=json.load(open(E.SPLIT)); t1b=set(SP['cells']['1B']['train']); sel=set(json.load(open(E.LIST_ea1))['windows']); v2={w['seg'] for w in json.load(open(E.V2S))['windows'] if w['part']=='TEST'}; rs={s for L_ in json.load(open(E.RES))['reserved'].values() for s in L_}
T=set(A[k]['n'] for k in A)
def cat(e):
    n=e['n']; seg=P.segs[e['w']]
    if n in sel or seg in v2 or seg in rs: return 'LIST_ea1/V2/RES window (stays excluded)'
    if n in t1b: return '1B-train window (T3 RP 1B trained there; fine for A3 R-0A)'
    if e['scroll'] not in ('PHerc0139','PHerc0814'): return 'other scroll (00P2)'
    return 'eligible window'
tk=set((int(z['w'][q]),tuple(int(v) for v in z['own'][q])) for q in range(len(z['w'])))
c=Counter(); cp={}
for k,e in A.items():
    if k in tk: continue
    g=cat(e)+(' | place in HUG' if e['place'] in hp else ' | NEW place'); c[g]+=1; cp.setdefault(g,set()).add(e['place'])
for g in sorted(c): print(f'not in TR2(i): {g}: {c[g]} letters, {len(cp[g])} places')
