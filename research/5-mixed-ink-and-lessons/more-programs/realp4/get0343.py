import json,os,sys,time,urllib.request as u,urllib.parse as q
from concurrent.futures import ThreadPoolExecutor as T
R=json.load(open('out/OTHER_SCROLLS.json')); L=[(k,s) for p,_,f in R['PHerc0343P'] for k,s in f if '2.215um' in k and 'new_canon' in k and k.endswith('.tif')]; t0=time.time()
def g(a):
    k,s=a; o='dl0343P/'+k.split('/')[2]+'.tif'
    if os.path.exists(o) and os.path.getsize(o)==s: return o,s
    d=u.urlopen(u.Request('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'+q.quote(k),headers={'User-Agent':'python'}),timeout=60).read(); open(o+'.t','wb').write(d); os.replace(o+'.t',o); return o,len(d)
with T(8) as ex: print(len(L),[(a.split('/')[-1][:24],b) for a,b in ex.map(g,L)],round(time.time()-t0),'s')
