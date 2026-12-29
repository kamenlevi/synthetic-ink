"""faces.py I N: lab mark's face() on every square and its turned back (front's 17 layers in reverse, mirrored left-right, turned by a quarter as lab lot's together.turned; the way by lot from the piece's md5) -> faces/ID_side.npy: uint8 [2,1184,1184]: found, data in all 17 layers. Prints nothing of a single square"""
import sys,os,json,hashlib; os.environ['OMP_NUM_THREADS']='1'; sys.dont_write_bytecode=True; sys.path.insert(0,'LABS/mark'); import numpy as np, twins as W
H='LABS/copy/BIG'; P='DISK/Prizes/LOT/packs'
def squares():
    o=[]
    for r,g in json.load(open(H+'/GROUND.json')).items():
        for p in g['packs']:
            for q in json.load(open(f'{P}/{p}/LIST.json'))['pieces']: o.append(dict(id=f'{p}_{q["piece"]}',roll=r,file=f'{P}/{p}/{q["file"]}',md5=q['md5'],way=1 if int(q['md5'][:8],16)%2 else -1))
    assert len(o)==76 and len({q['md5'] for q in o})==76; return o
def side(A,q,back): return np.rot90(A[::-1,:,::-1],q['way'],axes=(1,2)) if back else A
def load(q):
    A=np.load(q['file']); assert A.shape==(17,1184,1184) and A.dtype==np.uint8; return A
if __name__=='__main__':
    i,n=int(sys.argv[1]),int(sys.argv[2]); m=[]
    for q in squares()[i::n]:
        assert hashlib.file_digest(open(q['file'],'rb'),'md5').hexdigest()==q['md5'],'a square was changed'; A=load(q)
        for b in (0,1):
            f=f'{H}/faces/{q["id"]}_{b}.npy'
            if os.path.exists(f): continue
            V=np.ascontiguousarray(side(A,q,b)); z,ok=W.face(V[:16]); np.save(f+'.t.npy',np.stack([ok,(V>0).all(0)]).astype(np.uint8)); os.replace(f+'.t.npy',f)
    print('part',i,'done',flush=True)
