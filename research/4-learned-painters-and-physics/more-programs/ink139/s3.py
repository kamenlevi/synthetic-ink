"""lab ink139 s3.py: public anonymous listing / GET helper (0139 training pieces only)."""
import urllib.request, urllib.parse, re, sys, json
H='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'
def ls(p, d=''):
    o=[]; t=None
    while True:
        q={'list-type':'2','prefix':p,'max-keys':'1000'}; 
        if d: q['delimiter']=d
        if t: q['continuation-token']=t
        x=urllib.request.urlopen(H+'?'+urllib.parse.urlencode(q),timeout=40).read().decode()
        o+=re.findall(r'<Key>(.*?)</Key>.*?<Size>(\d+)</Size>',x)+[(k,'dir') for k in re.findall(r'<CommonPrefixes><Prefix>(.*?)</Prefix>',x)]
        m=re.search(r'<NextContinuationToken>(.*?)</Next',x)
        if not m or len(o)>3000: return o
        t=m.group(1)
def get(k,a=None,b=None):
    r=urllib.request.Request(H+urllib.parse.quote(k),headers={} if a is None else {'Range':f'bytes={a}-{b}'}); return urllib.request.urlopen(r,timeout=60).read()
