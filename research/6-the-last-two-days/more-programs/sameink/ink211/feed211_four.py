"""feed211.py LISTFILE N : lessons from LISTFILE (NAME FOOD JUDGE SEED STEPS VAR CROP BATCH; read anew before every start, so lines can be put in front), at most N readers at once, each through mem_gate, nice 5, reader211s.py; a lesson that was started or whose answer is stored is skipped; ends at the line END once nothing runs any more"""
import sys,os,time,subprocess
D='LABS/sameink/ink211/'; R='LABS/sameink/run/'; PY='python'; f,N=sys.argv[1],int(sys.argv[2]); began=set(); kids=[]
def running(): return sum(('reader211.py' in l or 'reader211s.py' in l) and 'Python' in l.split(' ')[0] for l in subprocess.run(['/bin/ps','-axo','args='],capture_output=True,text=True).stdout.split('\n'))
while True:
    kids=[k for k in kids if k.poll() is None]; nxt=None; end=False
    for l in open(f).read().split('\n'):
        t=l.split()
        if not t or l[0]=='#': continue
        if t[0]=='END': end=True; break
        if (t[0],t[3]) in began or os.path.exists(f'{R}A211_{t[0]}_{t[2].split("+")[0]}_{t[3]}.npy'): continue
        nxt=t; break
    if nxt is None:
        if end and not kids: break
        time.sleep(2); continue
    if running()>=N: time.sleep(2); continue
    if subprocess.run(['python3','-I','TOOLS/mem_gate.py','--need','2','--wait','900'],capture_output=True).returncode: print('gate says no',flush=True); time.sleep(30); continue
    n,food,jd,s,st,v,c,b=nxt; began.add((n,s)); kids.append(subprocess.Popen(['nice','-n','5',PY,'-P','-W','ignore','-u',D+'reader211s.py',n,food,jd,s,st],env={**os.environ,'VAR':v,'CROP':c,'BATCH':b},stdout=open(R+'tune211.log','a'),stderr=subprocess.STDOUT)); print(time.strftime('%T'),'began',n,s,flush=True); time.sleep(4)
print('FEED THROUGH',time.strftime('%F %T'),flush=True)
