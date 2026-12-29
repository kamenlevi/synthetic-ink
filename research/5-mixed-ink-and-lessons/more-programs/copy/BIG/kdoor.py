"""kdoor.py LIST.json: the GO line for K128, and the trainer's own door tried on it (and on a planted wrong one). Nothing is started"""
import sys,json,os; sys.dont_write_bytecode=True; C='LABS/copy'; sys.path.insert(0,C); os.chdir(C); import copyw_v5 as M
f=os.path.abspath(sys.argv[1]); J=json.load(open(f)); st='DISK/num_studio/gh/studio-softloss-20261023-ema.safetensors'
g=f"GO run=K128 trainer={M.md5(C+'/copyw_v5.py')} list={M.md5(f)} start=96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90 updates={J['updates']} peak=3e-5 bits=f16 warm=100 floor=.02 clip=1 decay=.01 mean=.995 near=4 save_every=250 look_every=400 aug=1 pull=fast"
def t(line,what):
    open(C+'/logs/kdoor_go.txt','w').write(line+'\n')
    try: h,tag,_=M.door('K128',f,J,st,go=C+'/logs/kdoor_go.txt'); print(what,'OPEN',{k:h[k] for k in ('updates','peak','bits','save_every','look_every','pull','aug','warm','mean','dice')})
    except SystemExit as e: print(what,'refused, code',e.code)
print(g); t(g,'the line:'); t(g.replace('list=','list=0'),'planted wrong list:'); t(g.replace('run=K128','run=K127'),'planted other name:')
import time; T=time.time(); M.check(f,lambda p:p); print(f'every file of the list has its md5 ({time.time()-T:.0f} s); the receipt lies beside the list, so the card doesn\'t wait for it')
