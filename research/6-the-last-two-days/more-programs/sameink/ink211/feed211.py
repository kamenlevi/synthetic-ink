"""feed211.py LISTFILE N : lessons from LISTFILE (NAME FOOD JUDGE SEED STEPS VAR CROP BATCH; read anew before every start, so lines can be put in front), at most N readers at once, each through mem_gate, nice 5, reader211s.py; a lesson that was started or whose answer is stored is skipped; ends at the line END once nothing runs any more"""
import sys,os,time,subprocess
D='LABS/sameink/ink211/'; R='LABS/sameink/run/'; PY='python'; f,N4=sys.argv[1],int(sys.argv[2]); UNTIL=sys.argv[3] if len(sys.argv)>3 else ''; MANY=int(sys.argv[4]) if len(sys.argv)>4 else N4; began=set(); kids=[]
def free():
    """share of the memory that is free, per cent (scheduler's condition: no new lesson under 40)"""
    o=subprocess.run(['/usr/bin/memory_pressure','-Q'],capture_output=True,text=True).stdout; return int(o.rsplit(':',1)[1].strip().rstrip('%')) if ':' in o else 0
def now(): return [l.split('reader211s.py ',1)[1].split() for l in subprocess.run(['/bin/ps','-axo','args='],capture_output=True,text=True).stdout.split('\n') if 'reader211s.py ' in l and 'Python' in l.split(' ')[0]]
def running(): return sum(('reader211.py' in l or 'reader211s.py' in l) and 'Python' in l.split(' ')[0] for l in subprocess.run(['/bin/ps','-axo','args='],capture_output=True,text=True).stdout.split('\n'))
while True:
    kids=[k for k in kids if k.poll() is None]; nxt=None; end=False
    for l in open(f).read().split('\n'):
        t=l.split()
        if not t or l[0]=='#': continue
        if t[0]=='END': end=True; break
        if (t[0],t[3]) in began or os.path.exists(f'{R}A211_{t[0]}_{t[2].split("+")[0]}_{t[3]}.npy'): continue
        nxt=t; break
    N=MANY if UNTIL and (time.time()<float(UNTIL) if UNTIL.isdigit() else time.strftime('%H:%M')<UNTIL) else N4
    if nxt is not None and (nxt[0],nxt[3]) in {(a[0],a[3]) for a in now() if len(a)>3}: began.add((nxt[0],nxt[3])); continue          # runs already, begun by an earlier feeder
    if nxt is None:
        if end and not kids and not now(): break
        time.sleep(2); continue
    if running()>=N or free()<40: time.sleep(3); continue
    if subprocess.run(['python3','-I','TOOLS/mem_gate.py','--need','2','--wait','900'],capture_output=True).returncode: print('gate says no',flush=True); time.sleep(30); continue
    n,food,jd,s,st,v,c,b=nxt; began.add((n,s)); kids.append(subprocess.Popen(['nice','-n','5',PY,'-P','-W','ignore','-u',D+'reader211s.py',n,food,jd,s,st],env={**os.environ,'VAR':v,'CROP':c,'BATCH':b},stdout=open(R+'tune211.log','a'),stderr=subprocess.STDOUT)); print(time.strftime('%T'),'began',n,s,'| running',running(),'of',N,'| memory free',free(),'%',flush=True); time.sleep(20 if N>4 else 4)
print('FEED THROUGH',time.strftime('%F %T'),flush=True)
