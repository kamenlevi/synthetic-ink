import sys,json; sys.path.insert(0,'LABS/ink139/code'); from s3 import *
S=[s for s in json.load(open('LABS/READERWORK/ds/SPLIT.json'))['segments'] if s['split']=='TRAIN' and s['sample']=='PHerc0500P2']; print(len(S)); s=S[0]; print({k:s[k] for k in s if k!='overlaps'}); b=f"PHerc0500P2/segments/{s['long']}/mesh/"
for k,z in ls(b,'/'): 
    if z=='dir' and 'tifxyz' in k: print(k[len(b):],[(f[len(k):],n) for f,n in ls(k)],(get(k+'meta.json').decode()[:60] , json.loads(get(k+'meta.json')).get('scale')))
print([k for k,_ in ls('PHerc0500P2/transforms/') if k.endswith('transform.json')])
