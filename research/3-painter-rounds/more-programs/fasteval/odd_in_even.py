""""""
import json,hashlib,numpy as np
L=json.loads(str(np.load('LABS/p4build/PLACES_P4_letters.npz',allow_pickle=False)['letters'])); W=json.load(open('DISK/paris4_places/build/pack/MANIFEST_V5.json'))['windows']; comp={q['win']:q['comp'] for q in W}
ev=lambda p:int(hashlib.md5((p+'V4FIT').encode()).hexdigest(),16)%2==0
for h in('P4A','P4B'):
    a=[e for e in L[h] if ev(comp[e['n']])]; o=[e for e in L[h] if not ev(comp[e['n']])]; w={e['n'] for e in a}; print(h,'even letters',len(a),'odd',len(o),'even windows',len(w),'odd letters inside them',sum(e['n'] in w for e in o),'| places per window: always one' if all(isinstance(comp[x],str) for x in w) else 'CHECK','| place in list equals window table:',all(e['place']==comp[e['n']] for e in L[h]))
