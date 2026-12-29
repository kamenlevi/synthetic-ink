"""manifest.py write|check FILE: md5 of every program, input and data folder a filed run leans on"""
import sys,os,hashlib,glob
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); md=lambda f:hashlib.md5(open(f,'rb').read()).hexdigest()
def lines():
    F=sorted(glob.glob(f'{H}/code/*.py'))+[f'{H}/out/{x}' for x in ('INK_0139.json','SPEC2.json','SPEC5.json','SPEC6.json','SPEC7.json','LIST_9c4.json','NETWIN.json','OPEN_WINDOWS.json','LOOK_a.npz','HOSTMEAN.npz','BARE92.json')]; o=[f'{md(f)} {os.path.relpath(f,H)}' for f in F if os.path.exists(f)]
    for d in ('big/L_a','big/G','big/S','big/V_m10b1','big/V_x_thick3b','big/V_x_nophase','big/V_x_blur2','big/V_x_far','big/V_x_other','big/V_x_noK','big/N','big/HOST'): h=hashlib.md5(); fs=sorted(f for f in glob.glob(f'{H}/{d}/*') if f.endswith(('.npz','.npy','.pt'))); [h.update((os.path.basename(f)+md(f)).encode()) for f in fs]; o.append(f'{h.hexdigest()} {d} ({len(fs)} files)')
    return o
def check(f): a,b=open(f).read().split('\n')[:-1],lines(); d=set(a)^set(b); assert not d,('changed since filing',sorted(d)[:6])
if __name__=='__main__': open(sys.argv[2],'w').write('\n'.join(lines())+'\n') if sys.argv[1]=='write' else check(sys.argv[2]); print('MANIFEST',sys.argv[1],'ok')
