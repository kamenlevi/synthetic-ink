"""Where does the 1.129 um scan cover the open half's windows? HEAD requests only (no scan value read)."""
import sys; sys.path.insert(0,'code'); import pub,json,http.client,numpy as np
from collections import Counter
R=json.load(open('out/OPEN_WINDOWS.json')); q=9.362/2.258
def head(path):
    c=getattr(pub.TL,'h',None) or http.client.HTTPSConnection(pub.HOST,timeout=30); pub.TL.h=c
    try: c.request('HEAD','/'+path); r=c.getresponse(); r.read(); return r.status==200
    except Exception: pub.TL.h=None; return head(path)
F={s:pub.Flat(s,'F1') for s in sorted({r[0] for r in R})}
def one(r):
    n=0
    for a in (128,384,640,896):
        for b in (128,384,640,896): y=int((r[3]+a)*q)//128; x=int((r[4]+b)*q)//128; n+=head(f'{F[r[0]].p}/0/{y}/{x}')
    return n/16
C=list(pub.EX.map(one,R)); json.dump(C,open('out/COVER_F1.json','w'))
print('windows',len(R),'fully inside the 1.129 scan',sum(c>.99 for c in C),'partly',sum(.05<c<=.99 for c in C))
for s in F: print(s,F[s].shape,'full:',sorted((r[1],r[2],round(r[7],3)) for r,c in zip(R,C) if r[0]==s and c>.99)[:12])
print(pub.flush())
