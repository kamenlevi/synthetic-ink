"""addlook_test.py: known answer. On r5page as parent, with r5ink139's own look handed in, r6look must be r5ink139's dials, value for value (paths aside). Then: one side only, a wrong md5, a table of the wrong side, a missing rule, a second run. Works in a temporary folder of its own."""
import json,hashlib,os,subprocess,sys,tempfile,shutil
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R5='LABS/loop_r5'; md=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest(); T=tempfile.mkdtemp(dir=f'{H}/tests'); bad=[]; J=lambda f: json.load(open(f)); V={n:f'{R5}/VERSION_{n}.json' for n in ('r5page','r5ink','r5ink139')}; pin=lambda f: f'{f}={md(f)}'
def say(n,ok,m=''): print(n+':','PASS' if ok else 'FAIL',m); ok or bad.append(n)
def fold(n):
    F=f'{T}/{n}'; os.makedirs(F); json.dump(dict(J(V['r5page']),name='r6parent'),open(f'{F}/VERSION_r6parent.json','w')); return F
def run(F,L,vi=None): r=subprocess.run([sys.executable,'-B',f'{H}/addlook6.py',F,L,vi or pin(V['r5ink']),pin(V['r5page'])],capture_output=True,text=True); return r.returncode,(r.stdout+r.stderr).strip()
def lookf(n,**q): f=f'{T}/{n}.json'; json.dump(dict(rule=f'{H}/ASK6b.md',rule_md5=md(f'{H}/ASK6b.md'),**q),open(f,'w')); return f
try:
    W=J(V['r5ink139']); C={s:J(W['dials'][s])['dials']['Ci'] for s in 'AB'}; strip=lambda d: {k:({q:x for q,x in v.items() if q not in ('path','tab')} if k=='Ci' and v else v) for k,v in d.items()}; get=lambda F,s: J(J(f'{F}/VERSION_r6look.json')['dials'][s])['dials']
    F=fold('both'); L=lookf('l1',**C); rc,o=run(F,pin(L)); say("(1) r5ink139's look on r5page gives r5ink139's dials, both sides",rc==0 and all(strip(get(F,s))==strip(J(W['dials'][s])['dials']) for s in 'AB'),o); rc,o=run(F,pin(L)); say('(2) a second run is refused',rc!=0,o[-60:])
    F=fold('one'); rc,o=run(F,pin(lookf('l2',A=None,B=C['B']))); say("(3) side B only: side A keeps the parent's dials",rc==0 and get(F,'A')==J(J(V['r5page'])['dials']['A'])['dials'] and strip(get(F,'B'))==strip(J(W['dials']['B'])['dials']),o)
    F=fold('md5'); rc,o=run(F,f'{L}={"0"*32}'); say('(4) wrong md5 refused',rc!=0,o[-60:]); rc,o=run(F,pin(lookf('l3',A=C['B'],B=C['B']))); say("(5) side B's table on side A refused",rc!=0,o[-60:]); g=lookf('l4',**C); q=J(g); q['rule_md5']='0'*32; json.dump(q,open(g,'w')); rc,o=run(F,pin(g)); say('(6) a look without its filed rule refused',rc!=0,o[-60:]); rc,o=run(F,pin(L),pin(V['r5ink139'])); say('(7) another row in place of r5ink refused',rc!=0,o[-60:]); say('(8) refusals leave nothing behind',os.listdir(F)==['VERSION_r6parent.json'])
finally: shutil.rmtree(T)
print('DONE','ALL PASS' if not bad else f'FAILS {bad}'); sys.exit(1 if bad else 0)
