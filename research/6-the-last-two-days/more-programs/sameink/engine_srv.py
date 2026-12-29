"""engine_srv.py MINUTES : loads the winner's net once and answers every TAG_win.npy with TAG_out.npy (inner 96 x 96), until MINUTES are over or a file STOP lies here"""
import sys,os,time,glob,numpy as np,coremltools as ct
D='LABS/sameink/run/'; t=time.time(); m=ct.models.CompiledMLModel('DISK/Prizes/ane/child/c0/net.mlmodelc',compute_units=ct.ComputeUnit.CPU_AND_NE); spec=ct.models.MLModel('DISK/Prizes/ane/child/c0/net.mlpackage',skip_model_load=True).get_spec().description; i=spec.input[0]; s=[int(v) for v in i.type.multiArrayType.shape]; print('ready',round(time.time()-t,1),'s',i.name,s,[o.name for o in spec.output],flush=True)
while time.time()-t<60*float(sys.argv[1]) and not os.path.exists(D+'STOP'):
    for f in sorted(glob.glob(D+'*_win.npy')):
        o=f.replace('_win.npy','_out.npy')
        if os.path.exists(o) and os.path.getmtime(o)>os.path.getmtime(f): continue
        if time.time()-os.path.getmtime(f)<1: continue
        X=np.load(f,mmap_mode='r'); b=time.time(); R=[]
        for c in X:
            r=m.predict({i.name:(np.clip(np.asarray(c).astype(np.float32),0,200)/255).reshape(s).astype(np.float16)}); y=[np.asarray(z) for z in r.values() if np.asarray(z).size==16384][0].reshape(128,128).astype(np.float32); y=y[16:112,16:112]; R.append(1/(1+np.exp(-y)) if (np.nanmin(y)<0 or np.nanmax(y)>1) else y)
        np.save(o+'.t.npy',np.stack(R)); os.replace(o+'.t.npy',o); print(os.path.basename(f),len(R),'windows',round(time.time()-b,1),'s; nan',round(float(np.isnan(np.stack(R)).mean()),4),'range',round(float(np.nanmin(R)),3),round(float(np.nanmax(R)),3),flush=True)
    time.sleep(1)
