import json,hashlib,numpy as np
d='LABS/first_painters/data/teach/paris4/kits/kit_P4A'; ev=lambda p:int(hashlib.md5((p+'V4FIT').encode()).hexdigest(),16)%2==0
J={w['win']:w for w in json.load(open(d+'/MANIFEST_V5.json'))['windows']}; st=json.load(open(d+'/STORES.json'))['stores']; pb=np.load(d+'/pap_0.npy',mmap_mode='r'); E=[]
for n,w in J.items():
    if n in st and ev(w['comp']):
        p=np.unpackbits(np.asarray(pb[st[n][1]]),axis=-1).astype(bool); E.append([1-p[y:y+576,x:x+576].mean() for y in (0,448) for x in (0,448)])
E=np.array(E); print('P4B even windows',len(E),'| tiles with >10 / 25 / 50 % off papyrus:',*(f'{(E>t).mean():.0%}' for t in (.1,.25,.5)),'| windows whose four tiles differ by more than 25 points:',f'{(np.ptp(E,1)>.25).mean():.0%}')
