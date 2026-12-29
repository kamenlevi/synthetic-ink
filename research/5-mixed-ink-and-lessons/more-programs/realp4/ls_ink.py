"""ls_ink.py: names and sizes of ink files of the segments of 0009B, 0343P, 0172, 0500P2 (public listing only, nothing downloaded but the lists)."""
import urllib.request as u, urllib.parse as q, re, json, sys
from concurrent.futures import ThreadPoolExecutor as T
B='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?list-type=2&max-keys=1000&'
def ls(p, n=2):
    dirs, files, tok = [], [], ''
    for _ in range(n):
        x=u.urlopen(u.Request(B+'prefix='+q.quote(p)+'&delimiter=/'+(('&continuation-token='+q.quote(tok,safe='')) if tok else ''),headers={'User-Agent':'python'}),timeout=25).read().decode()
        dirs+=re.findall(r'<Prefix>([^<]+/)</Prefix></CommonPrefixes>',x); files+=[(k,int(s)) for k,s in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',x)]; m=re.search(r'<NextContinuationToken>([^<]+)<',x); tok=m[1] if m else ''
        if not tok: break
    return dirs, files
def seg(p):
    try:
        d,f=ls(p); out=[(k,s) for k,s in f]; sub=[]
        for e in d:
            n=e[len(p):-1]; sub.append(n)
            if re.search('ink|label|pred',n) and '.zarr' not in n: out+=ls(e,1)[1]
        return p,sub,out
    except Exception as e: return p,['ERR '+repr(e)[:80]],[]
R={}
with T(12) as ex:
    for s in ('PHerc0009B','PHerc0343P','PHerc0172','PHerc0500P2'):
        D=ls(f'{s}/segments/')[0]; R[s]=list(ex.map(seg,D))
json.dump(R,open('out/OTHER_SCROLLS.json','w'),indent=1)
for s,L in R.items():
    print('==',s,len(L),'segments')
    for p,sub,f in L:
        ink=[(k.split('/')[-1],round(z/1e6,2)) for k,z in f if re.search('ink|label|pred',k[len(p):])]; zi=[n for n in sub if re.search('ink|label|pred',n)]
        print('  ',p.split('/')[-2][:42],'|',ink[:4] or '', '|',zi or '','|',[n for n in sub if n not in zi][:4])
