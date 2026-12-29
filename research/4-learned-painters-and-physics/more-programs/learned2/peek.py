import sys,json,csv,numpy as np
sys.path.insert(0,'LABS/learned/code')
import prep as Q
R=Q.donors('B'); kit=f"{Q.KITS}/kit_P4B"; st=json.load(open(f'{kit}/STORES.json'))['stores']; W={q['win']:q for q in json.load(open(f'{kit}/MANIFEST_V5.json'))['windows']}
sv,T,PB=(np.load(f'{kit}/{n}_0.npy',mmap_mode='r') for n in ('sv','t','pap')); print(sv.shape,T.shape,PB.shape)
w=sorted({r['window'] for r in R}); print(len(w),w[:3]); print({k:(v if len(str(v))<200 else '...') for k,v in W[w[0]].items()}); print(st[w[0]])
for n in w[:87:12]:
    t=np.array(T[st[n][1]]); print(n,t.shape,'marked',round(float((t>=128).mean()),3)); r=(t>=128).mean(1); print(' rows',[round(float(x),2) for x in r.reshape(-1,8).mean(1)] if t.shape[0]%8==0 else t.shape); c=(t>=128).mean(0); print(' cols',[round(float(x),2) for x in c[:len(c)//8*8].reshape(-1,8).mean(1)])
