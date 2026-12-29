"""foods.py : the foods of the last try (the test rules, A9). Three rounds, one judge each (PLACE_B, PLACE_C, PLACE_D); teachers are PLACE_A and the other two. Made windows of teacher X: its ink and bare pieces on the papyrus of the round's two other teachers, never of the judge. Per ink crop of X by lot (seed 9): 1 window (sw, as many as the own food has) and 3 windows (sx, three times as many). -> run/R211_sw_JUDGE_X.npz, R211_sx_JUDGE_X.npz"""
import glob,numpy as np; B='DISK/Prizes/SAMEINK/B211X/'; O='LABS/sameink/run/'; ALL=('PLACE_A','PLACE_B','PLACE_C','PLACE_D'); r=np.random.default_rng(9)
for J in ('PLACE_B','PLACE_C','PLACE_D'):
    for X in ALL:
        if X==J: continue
        Z=[(Y,np.load(f)) for Y in ALL if Y not in (X,J) for f in sorted(glob.glob(f'{B}q_{X}_{Y}_[0-9].npz'))]; x=np.concatenate([z['ours'] for _,z in Z]); y=np.concatenate([z['y'] for _,z in Z]); pc=np.concatenate([z['piece'] for _,z in Z]); I=np.concatenate([z['info'] for _,z in Z]); host=np.concatenate([[Y]*len(z['y']) for Y,z in Z]); assert all(str(q).startswith(X) for q in pc); y=np.where((x>0).all(1),y,255).astype(np.uint8); one=[];three=[]
        for j in np.unique(I[:,0]): k=r.permutation(np.flatnonzero(I[:,0]==j)); one.append(k[0]); three+=list(k[:3])
        n=len(np.load(f'{O}R211_own_{X}.npz')['x'])
        for t,i in (('sw',np.sort(one)),('sx',np.sort(three))): np.savez(f'{O}R211_{t}_{J}_{X}.npz',x=x[i],y=y[i],piece=pc[i]); print('judge',J,'| teacher',X,t,len(i),'windows (own',n,') | pieces',len(set(pc[i])),'| hosts',{Y:int((host[i]==Y).sum()) for Y in ALL if (host[i]==Y).any()},'| ink',round(float((y[i]==1).mean()),3),'bare',round(float((y[i]==0).mean()),3),flush=True)
