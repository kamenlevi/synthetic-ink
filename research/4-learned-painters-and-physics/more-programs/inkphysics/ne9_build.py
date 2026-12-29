"""ne9_build.py: EPOCH 9 of the First Letters winner's net for this Mac's Neural Engine, with its INNER NUMBERS. lab ane's studio_build.py (md5 a62dc78d41a1108b73daa430150d0603, read as text, not changed) builds the net op by op; only this is new: other weights, other scales (ne9_calib.py), files in my own folder, and five more answers: the bottleneck and the four decoder steps, each averaged over its layers and, where finer than 4 px, over 4 x 4 px (what lab copy's inner.py hears). Run with lab ane's own python (coremltools 9.0). -> big/NE9/net.mlpackage, net.mlmodelc"""
import sys,os,hashlib,time; os.environ['OMP_NUM_THREADS']='1'; sys.dont_write_bytecode=True; O='LABS/inkphysics/big/NE9'; f='LABS/ane/w/studio_build.py'; s=open(f).read(); assert hashlib.md5(s.encode()).hexdigest()=='a62dc78d41a1108b73daa430150d0603','the build program changed'
def sub(a,b):
    global s; assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
sub("'DISK/num_studio/gh/studio-softloss-20261023-ema.safetensors'","'LABS/inkphysics/big/CARD/epoch9.safetensors'"); sub("d = 'DISK/Prizes/ane/w/w16'",f"d = '{O}/w16'")
sub("    def body(x):\n","""    INN = []
    def hear(x, name):
        D, h, m = sz(x.l); q = layers(x); a = q[0]
        for b in q[1:]: a = mb.add(x=a, y=b)
        a = mb.mul(x=a, y=f16(1 / D)); k = h // 32
        INN.append(mb.avg_pool(x=a, kernel_sizes=[k, k], strides=[k, k], pad_type='valid', name=name) if k > 1 else mb.identity(x=a, name=name))
    def body(x):
""")
sub("            if i < 4: K.append(x);","            if i == 4: hear(x, 'n640')\n            if i < 4: K.append(x);"); sub("            for n in range(D_[j]): x = block(x, f'dec.{j}.{n}')\n","            for n in range(D_[j]): x = block(x, f'dec.{j}.{n}')\n            hear(x, ('n384', 'n192', 'n96', 'n48')[j])\n"); sub("name='far')]","name='far')] + INN")
s=s[:s.index("if __name__ == '__main__':")]; g={'__name__':'studio_build_e9'}; exec(compile(s,'studio_build_e9','exec'),g); np,ct=g['np'],g['ct']; t=time.time(); p=g['build'](g['Weights'](),np.load(f'{O}/scales.npz'),'KKKKK'); m=ct.convert(p,convert_to='mlprogram',compute_precision=g['PRE'],minimum_deployment_target=ct.target.macOS15,compute_units=ct.ComputeUnit.CPU_AND_NE,skip_model_load=True); m.save(f'{O}/net.mlpackage'); print('built',f'{time.time()-t:.0f}s',flush=True); print(ct.utils.compile_model(f'{O}/net.mlpackage',f'{O}/net.mlmodelc'),'COMPILED',f'{time.time()-t:.0f}s')
