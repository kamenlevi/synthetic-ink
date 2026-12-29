"""lite6.py FOLDER SIDE dose|rows|probe|prove: tests/full6.py, unchanged, on a LIGHT build. dv_measure.Painter runs the genuine builder; only what painting never touches is left out: the pool of real training crops (T3.pool 'RP'), the cutting and ordering of cell 0B's windows that feeds nothing else (T3.world keeps its ink donors), and the batch mixer around the paint pool. Same windows, ink donors, host table, labels, strengths and random streams.
Proof: probe prints the builder's own counts and one md5 over everything the painter reads; prove repaints crops that a genuine full build painted (lab design5's previews) and compares every byte. Stops itself above LITE_GB (default 1.0) of real footprint."""
import sys,os,time,ctypes,traceback,threading,hashlib,runpy,types; T0=time.time(); LIM=float(os.environ.get('LITE_GB','1.0')); _L=ctypes.CDLL('/usr/lib/libproc.dylib')
def fp(): b=ctypes.create_string_buffer(512); _L.proc_pid_rusage(os.getpid(),2,b); return int.from_bytes(b.raw[72:80],'little')/1e9
PK=[0.,'start']; TR=[(0.,0,'','')]
def dog():
    while True:
        f=fp()
        if f>PK[0]: PK[0]=f
        if f-TR[-1][0]>.1: TR.append((f,round(time.time()-T0,1),PK[1],sys._current_frames()[threading.main_thread().ident].f_code.co_name))
        if f>LIM: print('trace',[(round(a,2),b,c,d) for a,b,c,d in TR],flush=True); print(f'STOPPED by my own limit: {f:.2f} GB above {LIM} at stage {PK[1]}, {time.time()-T0:.0f} s',flush=True); traceback.print_stack(sys._current_frames()[threading.main_thread().ident],limit=5,file=sys.stdout); sys.stdout.flush(); os._exit(9)
        time.sleep(.05)
threading.Thread(target=dog,daemon=True).start()
F,s,part=os.path.realpath(sys.argv[1]),*sys.argv[2:4]; me=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,F); av=sys.argv[:]; sys.argv=['x']; import dv_measure as DM; import numpy as np
DR=DM.DR; R2=DR.R2; T3=R2.T3; mk=T3.pool; T3.pool=lambda arm,*a,**k: (print('   left out: real training pool',arm,flush=True) if arm=='RP' else mk(arm,*a,**k)); mix=lambda real,sw,*a: types.SimpleNamespace(paint=sw); R2.X15.MixB=mix; R2.N.MixD=mix
class Spool:
    """a list of arrays, kept in an unnamed temporary file and mapped, not held in memory; read like the list it replaces"""
    def __init__(s): import tempfile; s.f=tempfile.TemporaryFile(dir=f'{os.path.dirname(me)}/out'); s.at=[]; s.n=0; s.m=None
    def append(s,x): x=np.ascontiguousarray(x); s.f.write(x.tobytes()); s.at.append((s.n,x.shape,x.dtype)); s.n+=x.nbytes; s.m=None
    def __len__(s): return len(s.at)
    def __getitem__(s,i):
        if s.m is None: s.f.flush(); s.m=np.memmap(s.f,np.uint8,'r')
        o,sh,dt=s.at[int(i)]; return np.asarray(s.m[o:o+int(np.prod(sh))*dt.itemsize]).view(dt).reshape(sh)
    def __iter__(s): return (s[i] for i in range(len(s)))
def spooled(cls,n):
    def put(o,v): (isinstance(v,list) and not v) or sys.exit(f'{n}: not an empty list'); o.__dict__['_sp_'+n]=Spool()
    setattr(cls,n,property(lambda o: o.__dict__['_sp_'+n],put))
def mapped(cls,n):
    """the same for one big array: a writable map of an unnamed temporary file"""
    def put(o,v):
        if v is o.__dict__.get('_mp_'+n): return
        import tempfile; f=tempfile.TemporaryFile(dir=f'{os.path.dirname(me)}/out'); m=np.memmap(f,v.dtype,'w+',shape=v.shape); m[...]=v; m.flush(); o.__dict__['_mp_'+n]=m
    setattr(cls,n,property(lambda o: o.__dict__['_mp_'+n],put))
import items3; [mapped(items3.cg5.Pack,n) for n in ('t','strip','pap')]; spooled(T3.Ink,'D'); [spooled(items3.cg5.Pack,n) for n in ('hal','lab','bad')]          # donors' changes; label maps of the 140 donor windows
_pk={}; _Pack=items3.cg5.Pack
def Pack1(*a,**k): q=repr((a,k)); _pk.setdefault(q,None) or _pk.update({q:_Pack(*a,**k)}); return _pk[q]          # the builder makes the same read-only helper twice with the same inputs; once is enough
items3.cg5.Pack=Pack1
def world(a,px,a2,c,s,sp,paint): PK[1]='Data'; D=T3.A.Data(a.pack,int(c[0])); PK[1]='Ink'; I=T3.Ink(f'{a.ink}/ink_{c}',c,a.pack,D,T3.A.md5f(a.split),False); PK[1]='Ink done'; return D,None,None,None,I          # T3.world's own last line, for the ink alone
T3.world=world
def dv_probe(P):
    """md5 of all the painter reads: window order, papyrus (every 64th px), label maps, scaling, donors and their strengths"""
    h=hashlib.md5(); p,i=P.pool,P.ink; h.update(repr(list(p.w)).encode()); [h.update(np.ascontiguousarray(np.asarray(v)[:,::8,::8]).tobytes()) for v in p.v]; [h.update(np.ascontiguousarray(l).tobytes()) for l in p.lab]; h.update(repr([(float(a),float(b)) for a,b in p.st]).encode()); [h.update(np.ascontiguousarray(np.asarray(x)).tobytes()) for x in (i.I,i.lab,i.M,i.sc.astype('U') if hasattr(i.sc,'astype') else np.array(list(map(str,i.sc))))]; [h.update(np.ascontiguousarray(i.D[q]).tobytes()) for q in range(0,len(i.D),16)]; h.update(repr([int(P.sm),list(i.w),sorted(i.iqr.items())]).encode()); return h.hexdigest()
if __name__=='__main__':
    for n,o in (('T3.world',(T3,'world')),('mbuild.world',(R2.mbuild,'world')),('paint_source',(R2.mbuild,'paint_source'))):
        f=getattr(*o)
        def g(*a,_f=f,_n=n,**k): PK[1]=_n; t=time.time(); r=_f(*a,**k); print(f'   {_n}: {time.time()-t:.0f} s, footprint now {fp():.2f} GB, peak {PK[0]:.2f}',flush=True); PK[1]='after '+_n; return r
        setattr(*o,g)
    if part=='probe': P=DM.Painter(s,f'{F}/dials/BASE_{s}.json'); print(s,'probe',dv_probe(P),'| peak footprint',round(PK[0],2),'GB,',round(time.time()-T0),'s'); sys.exit(0)
    if part=='prove':          # FOLDER = round 5's own. crops_loop.py 9a8d64a3, unchanged, on this light build must give lab design5's preview files, which a genuine full build gave: every field of every crop, four rows, spent draws 100000-100149
        import tempfile; sys.path.insert(0,'LABS/diverse_v3/v4/r1/code'); import crops_loop as CL; CL.md5f(CL.__file__)=='9a8d64a33479c5348713f51ed3c6a3d0' or sys.exit('crops_loop.py'); real=DM.Painter; P=real(s,f'{F}/dials/DIALS_{s}_r5parent.json'); bad=0; print(s,'probe',dv_probe(P),flush=True)
        def again(side,d): side==s or sys.exit('side'); P.Don=DR.load_dials(d,False,DR.CELLS[P.cell]['side'])[0]; return P
        DM.Painter=again
        for r in ('r5parent','r5page','r5ink','r5ink139'):
            with tempfile.TemporaryDirectory(dir=f'{os.path.dirname(me)}/out') as td: CL.paint(dict(A='P4B',B='P4A')[s] if CL.SIDE[dict(A='P4B',B='P4A')[s]]==s else dict(A='P4A',B='P4B')[s],'LOOP',f'{F}/VERSION_{r}.json',100000,100150,f'{td}/c.npz'); a,b=(dict(np.load(x)) for x in (f'{td}/c.npz',f'{F}/out/T0PRE_{r}_{s}.npz'))
            df=[k for k in sorted(set(a)|set(b)) if k not in a or k not in b or not np.array_equal(a[k],b[k])]; bad+=bool(df); print(f"{s} {r}: {len(b['X'])} crops of the full build, all {len(b)} fields {'the same: PASS' if not df else 'DIFFER in '+str(df)+': FAIL'}; {time.time()-T0:.0f} s, peak footprint {PK[0]:.2f} GB",flush=True)
        print(s,'DONE','ALL PASS' if not bad else 'FAILS'); sys.exit(1 if bad else 0)
    sys.argv=[f'{me}/full6.py',F,s,part]; runpy.run_path(f'{me}/full6.py',run_name='__main__')
