"""shares.py : the foods of foods.py once more, letter for letter, nothing written: per round and teacher the grain of bare over ink inside a window and how much the busiest tenth gives (ink crops; bare blocks of 64 px), with errors (windows drawn again)."""
import numpy as np,cv2,collections; cv2.setNumThreads(1); f4=np.float32; G=lambda a,s:cv2.GaussianBlur(a,(0,0),s); bx=lambda a:cv2.boxFilter(a,-1,(7,7),borderType=cv2.BORDER_REFLECT); rr=np.random.default_rng(0); OUT={}
def top(k): c=collections.Counter(k); n=max(1,round(len(c)/10)); return sum(v for _,v in c.most_common(n))/len(k)
def rec(t,J,X,I,x,y,pc):
    q=[]; p=[]
    for a,b,c in zip(x,y,pc):
        i,z=b==1,b==0
        if i.sum()<200 or z.sum()<200: continue
        S=a.astype(f4); g=np.stack([bx(np.abs(s-G(s,1.))) for s in S[3:13]]); q.append(np.log(g[:,z].mean()/g[:,i].mean())); p.append(c)
    q=np.array(q); p=np.array(p); u=np.unique(p); by=[np.flatnonzero(p==c) for c in u]; e=np.exp([np.concatenate([q[by[k]] for k in rr.integers(len(u),size=len(u))]).mean() for _ in range(500)]); ink=[int(a[0]) for a in I]; ba=[(int(a[4]),int(a[5])//64,int(a[6])//64) for a in I]; OUT[t,J,X]=(np.exp(q.mean()),np.percentile(e,2.5),np.percentile(e,97.5),top(ink),top(ba),len(set(ba)),len(I))
s=open('LABS/sameink/ink211/foods_even.py').read(); a="np.savez(f'{O}even/R211_{t}_{J}_{X}.npz',x=x[i],y=y[i],piece=pc[i])"; assert s.count(a)==1; s=s.replace(a,"rec(t,J,X,I[i],x[i],y[i],pc[i])"); i0=s.index("; print('judge'"); s=s[:i0]+"\n"; exec(s)
print(' ; '.join(f'{J}<-{X} {t}: grain {v[0]:.3f} [{v[1]:.2f}, {v[2]:.2f}], tenth ink {v[3]:.3f} bare {v[4]:.3f} of {v[5]} blocks' for (t,J,X),v in OUT.items() if t=='sx'))
