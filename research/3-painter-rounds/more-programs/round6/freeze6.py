"""freeze6.py: ONE folder for one round 6, with every file that decides the paint, taken by md5 from the files round 5's winner was trained from. Nothing is taken because a file of that name lies there.

BASE = r5page | r5ink | pageblank (r5page + round 5's Bg labels, capped). V5.json = the VERSION file of the row that is the parent (r5page's for pageblank). V139.json = r5ink139's VERSION file, needed for r6mix and r6both; Paris 4's look comes from the parent's own dials, so these two rows exist only on r5ink.
'test' takes the files as they lie, stand-in looks for every base, and a folder name ending in _test.
Then: tests/full6.py FOLDER A dose, B dose; mkver6.py FOLDER; full6.py FOLDER A rows, B rows; mkver6.py FOLDER lock."""
import json, hashlib, os, sys
H=os.path.dirname(os.path.abspath(__file__)); R5='LABS/loop_r5'; rd=lambda f: open(f,'rb').read(); md=lambda f: hashlib.md5(rd(f)).hexdigest(); name,base=sys.argv[1:3]; test=sys.argv[3]=='test'; base in ('r5page','r5ink','pageblank') or sys.exit('base?')
def pinned(a): f,m=a.rsplit('=',1); md(f)==m or sys.exit(f'{f}: {md(f)}, not {m}'); v=json.load(open(f)); all(md(v['dials'][s])==v['dials_md5'][s] for s in 'AB') or sys.exit(f'{f}: its dials files have changed'); md(v['dir']+'/dv.py')==v['dv_md5'] or sys.exit(f'{f}: its dv.py has changed'); return v
row='r5page' if base=='pageblank' else base
if test: name+='_test'; V=json.load(open(f'{R5}/VERSION_{row}.json')); V=dict(V,dials_md5={s:md(V['dials'][s]) for s in 'AB'},dv_md5=md(V['dir']+'/dv.py'))
else: V=pinned(sys.argv[3]); V['name']==row or sys.exit(f"that is {V['name']}, not {row}")
src=open(f'{H}/dv.py').read(); f"dv.py {V['dv_md5']})" in src[:400] or sys.exit("round 6's dv.py was not made from the dv.py this winner was trained with: run mk_dv6.py"); D={s:json.load(open(V['dials'][s])) for s in 'AB'}
all(D[s]['side']==s and (D[s]['dials'].get('Pg') or {}).get('key')==dict(A=1,B=2)[s] for s in 'AB') or sys.exit('base dials'); F=f'{H}/frozen/{name}'; os.path.exists(F) and sys.exit(f'{F} exists'); os.makedirs(F+'/dials'); os.makedirs(F+'/tables'); os.makedirs(F+'/out')
for f in ('dv.py','dv_run.py','dv_measure.py','look6.py','dose.py','crops6.py','mkver6.py'): open(f'{F}/{f}','wb').write(rd(f'{H}/{f}'))
for s in 'AB': open(f'{F}/dials/BASE_{s}.json','wb').write(rd(V['dials'][s]))
look=False
def own(q,s,e):          # a look's module and table, copied into the folder and checked
    m=f"{F}/tables/mod_{q['md5'][:8]}.py"; t=f'{F}/tables/LOOK_{e}_{s}.json'; b,c=rd(q['path']),rd(q['tab']); (hashlib.md5(b).hexdigest(),hashlib.md5(c).hexdigest())==(q['md5'],q['tab_md5']) or sys.exit(f'look {e} {s} has changed'); open(m,'wb').write(b); open(t,'wb').write(c); return dict(path=m,md5=q['md5'],tab=t,tab_md5=q['tab_md5'])
if test or (base=='r5ink' and len(sys.argv)>4):
    W=None if test else pinned(sys.argv[4]); W is None or W['name']=='r5ink139' or sys.exit('second file: r5ink139'); look=True
    for s in 'AB': q=json.load(open(f'{H}/tables/MIXTEST_{s}.json')) if test else dict(a=D[s]['dials']['Ci'],b=json.load(open(W['dials'][s]))['dials']['Ci']); json.dump(dict(side=s,train_half=dict(A='P4B',B='P4A')[s],a=own(q['a'],s,'a'),b=own(q['b'],s,'b'),p0=1/3,p1=1/3),open(f'{F}/tables/MIX_{s}.json','w'),indent=1)
fs=sorted(os.path.relpath(os.path.join(d,f),F) for d,_,g in os.walk(F) for f in g); json.dump(dict(name=name,base=base,test=test,parent=dict(name=V['name'],dv_md5=V['dv_md5'],dials_md5=V['dials_md5'],version_md5=None if test else sys.argv[3].rsplit('=',1)[1]),mix=look,files={f:md(f'{F}/{f}') for f in fs}),open(f'{F}/BASE.json','w'),indent=1); print(F,'BASE.json',md(f'{F}/BASE.json'),'mix and both:',look)
