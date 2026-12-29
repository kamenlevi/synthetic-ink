"""mkver6.py FOLDER [lock]: the dials and VERSION files of one frozen round 6 folder (freeze6.py). It stops if any file differs from BASE.json or if a dose was measured with other files.
r6parent = the base (pageblank: with its extra blanks capped); r6whole, r6bare = base + Pg whole with the caps of DOSE.json; r6mix = base with its look replaced by look6; r6both = whole + mix. lock: all files read-only, after the full tests have passed."""
import json, hashlib, os, sys
F=os.path.realpath(sys.argv[1]); md=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest(); BA=json.load(open(f'{F}/BASE.json')); [md(f'{F}/{f}')==m or sys.exit(f'{f} has changed since the folder was made') for f,m in BA['files'].items()]; DO=json.load(open(f'{F}/DOSE.json')); all(DO[s]['base_json_md5']==md(f'{F}/BASE.json') for s in 'AB') or sys.exit('DOSE.json was measured with another BASE.json')
B={s:json.load(open(f'{F}/dials/BASE_{s}.json')) for s in 'AB'}; Q={s:dict(B[s]['dials'],Bg=1) if BA['base']=='pageblank' else dict(B[s]['dials']) for s in 'AB'}
par=lambda s: dict(Q[s],Pg=dict(Q[s]['Pg'],**DO[s]['parent'])); pg=lambda s,k: dict(Q[s],Bg=0,Pg=dict(Q[s]['Pg'],**DO[s][k])); lk=lambda s: dict(Ci=dict(path=f'{F}/look6.py',md5=md(f'{F}/look6.py'),tab=f'{F}/tables/MIX_{s}.json',tab_md5=md(f'{F}/tables/MIX_{s}.json')))
rows=dict(r6parent=par,r6whole=lambda s: pg(s,'whole'),r6bare=lambda s: pg(s,'bare')); rows.update(dict(r6mix=lambda s: dict(par(s),**lk(s)),r6both=lambda s: dict(pg(s,'whole'),**lk(s))) if BA['mix'] else {}); T='_test' if BA['test'] else ''
for n,f in rows.items():
    v=dict(name=n+T,dir=F,dv_md5=md(f'{F}/dv.py'),base=BA['base'],parent=BA['parent'],base_json_md5=md(f'{F}/BASE.json'),dose_md5=md(f'{F}/DOSE.json'),files=BA['files'],dials={},dials_md5={})
    for s in 'AB': p=f'{F}/dials/DIALS_{s}_{n}{T}.json'; json.dump(dict(B[s],dials=f(s),note=f"{n}{T}: {BA['base']} {BA['parent']['dials_md5'][s][:8]} + lab round6"),open(p,'w'),indent=1); v['dials'][s]=p; v['dials_md5'][s]=md(p)
    json.dump(v,open(f'{F}/VERSION_{n}{T}.json','w'),indent=1); print(n+T,md(f'{F}/VERSION_{n}{T}.json'))
if 'lock' in sys.argv[2:]: [os.chmod(os.path.join(d,f),0o444) for d,_,g in os.walk(F) for f in g if not d.endswith('/out')]; print('locked: read-only')
