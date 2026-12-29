"""net5.py lesson | teach NAME LESSON SEED [NAME LESSON SEED ..] : THE SMALL PICTURE NET TAUGHT BY THE NEW INK AND ITS TWINS (development; the reader, the crops, the pairing and the eight rounds are those of net_lesson3.py and net_run.py; only the ink differs).
lesson  from big/HOST5: big/N/<L>_x.npy and _y.npz; every made crop beside a crop WITHOUT INK of the same place
 calc5  ink against untouched     calc5n none ..     calc5t torn ..     calc5e even against untouched (four lessons, three of them wrong physics)
 calc5x ink against, by lot, untouched, none, torn or even: what is ink's matter and not only its shape
teach   -> big/N/net_<NAME>.pt, then the windows of out/UP_LIST.json (scan only) -> big/N/up_<NAME>.npy"""
import sys,os,glob,json,time; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np; H='LABS/inkphysics'; mode=sys.argv[1]
def lesson():
    L={'calc5':'ink','calc5n':'none','calc5t':'torn','calc5e':'even','calc5x':'ink'}; L={q:L[q] for q in (sys.argv[2].split(',') if len(sys.argv)>2 else L)}; D={k:[[],[],[]] for k in L}; rng=np.random.default_rng(2); rx=np.random.default_rng(55)
    for f in sorted(glob.glob(f'{H}/big/HOST5/*.npz')):
        z=np.load(f)
        if 'bad' in z.files: continue
        z={k:z[k] for k in z.files}
        for v in range(3):
            full=z[f'm{v}'].reshape(11,16,11,16).mean((1,3)); on=full>.9; bare=full==0; n=0
            for a,b in rng.permutation([(i,j) for i in range(4) for j in range(4)]):
                y=on[a:a+8,b:b+8]; k=y[1:7,1:7].sum()
                if k<2: continue
                mk=(y|bare[a:a+8,b:b+8]).astype(np.float32); s=np.s_[:,a*16:a*16+128,b*16:b*16+128]; other=('C',f'Vnone{v}',f'Vtorn{v}',f'Veven{v}')[int(rx.integers(4))] if 'calc5x' in L else 'C'
                for q,arm in L.items(): X,Y,M=D[q]; X.append(z[f'V{arm}{v}'][s]); Y.append(y.astype(np.float32)); M.append(mk); X.append(z[other if q=='calc5x' else 'C'][s]); Y.append(y*np.float32(0)); M.append(mk)
                n+=1
                if n==6: break
    for q,(X,Y,M) in D.items(): np.save(f'{H}/big/N/{q}_x.npy',np.array(X,np.uint8)); np.savez(f'{H}/big/N/{q}_y.npz',Y=np.array(Y,np.float32),M=np.array(M,np.float32)); print(q,len(X),'crops, inked cells',int(np.sum(Y)),flush=True)
def teach():
    import torch,net as NN; torch.set_num_threads(1); L=json.load(open(f'{H}/out/UP_LIST.json')); v=np.load('DISK/Prizes/atra9/new139up/v.npy',mmap_mode='r'); a=sys.argv[2:]
    for name,les,seed in zip(a[::3],a[1::3],a[2::3]):
        w=f'{H}/big/N/net_{name}.pt'; t=time.time()
        if not os.path.exists(w): z=np.load(f'{H}/big/N/{les}_y.npz'); n=NN.train(np.load(f'{H}/big/N/{les}_x.npy',mmap_mode='r'),z['Y'],z['M'],seed=int(seed),epochs=8,pairs=True,log=name); torch.save(n.state_dict(),w)
        n=NN.Net(); n.load_state_dict(torch.load(w)); n.eval(); f=f'{H}/big/N/up_{name}.npy'
        if not os.path.exists(f): np.save(f,np.stack([NN.read(n,np.asarray(v[l[0]])) for l in L]))
        print(name,'TAUGHT AND READ',len(L),f'{time.time()-t:.0f}s, {time.process_time():.0f}s of processor',flush=True)
dict(lesson=lesson,teach=teach)[mode]()
