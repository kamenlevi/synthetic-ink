"""addlook6.py: the reserved row r6look = the folder's parent with ANOTHER ink look and nothing else (DESIGN6.md, ASK6b.md). Needs the judge's yes, and a look with its own filed rule and a PASS of its code.

LOOK.json = {"rule": path, "rule_md5": md5, "A": {"path","md5","tab","tab_md5"} or null, "B": the same or null}: a module and a table per side, as round 5's dial Ci takes them. null = that side keeps the parent's look (its paint is then the parent's own).
V5ink.json = round 5's VERSION_r5ink.json: a Ci look replaces the older ink dials, and r5ink is where round 5 switched them off, so those come from there.
Writes FOLDER/look/ (copies, dials) and FOLDER/VERSION_r6look.json. Stops if anything but the ink would differ from the parent."""
import json, hashlib, os, sys
rd=lambda f: open(f,'rb').read(); md=lambda f: hashlib.md5(rd(f)).hexdigest()
def pin(a): f,m=a.rsplit('=',1); md(f)==m or sys.exit(f'{f}: {md(f)}, not {m}'); return json.load(open(f))
def dials(par,ink,page,ci):
    """parent's dials with r5ink's ink dials and the new look; page = r5page's dials, to know which dials are ink"""
    keys=sorted(k for k in set(ink)|set(page) if ink.get(k)!=page.get(k)); any(k in ('Pg','Bg','St','Nb') for k in keys) and sys.exit(f'r5ink differs from r5page in more than ink: {keys}')
    d=dict(par)
    for k in keys:
        if k in ink: d[k]=ink[k]
        else: d.pop(k,None)
    d['Ci']=ci; bad=[k for k in set(d)|set(par) if d.get(k)!=par.get(k) and k not in keys+['Ci']]; bad and sys.exit(f'more than the ink differs: {bad}'); return d
def main(F,L,VI,VP):
    F=os.path.realpath(F); q=pin(L); q.get('rule') and md(q['rule'])==q['rule_md5'] or sys.exit('the look has no filed rule, or its rule has changed'); (q['A'] or q['B']) or sys.exit('no look for either side'); vi,vp=pin(VI),pin(VP); (vi['name'],vp['name'])==('r5ink','r5page') or sys.exit('need r5ink and r5page')
    P=json.load(open(f'{F}/VERSION_r6parent.json')); o=f'{F}/look'; os.path.exists(o) and sys.exit(f'{o} exists'); D={}
    for s in 'AB':
        md(P['dials'][s])==P['dials_md5'][s] and all(md(v['dials'][s])==v['dials_md5'][s] for v in (vi,vp)) or sys.exit('dials have changed'); J=json.load(open(P['dials'][s]))
        if q[s]:
            c=q[s]; (md(c['path']),md(c['tab']))==(c['md5'],c['tab_md5']) or sys.exit(f'look {s} has changed'); t=json.load(open(c['tab'])); t.get('side') in (s,'both') or sys.exit(f"look {s}: its table is for side {t.get('side')}")
            g=lambda v: json.load(open(v['dials'][s]))['dials']; J['dials']=dials(J['dials'],g(vi),g(vp),dict(path=f"{o}/mod_{s}_{c['md5'][:8]}.py",md5=c['md5'],tab=f'{o}/LOOK_{s}.json',tab_md5=c['tab_md5']))
        J['note']=f"r6look: r6parent {P['dials_md5'][s][:8]}, "+('another ink look and nothing else' if q[s] else "unchanged: no look for this side"); D[s]=J
    os.makedirs(o); v=dict(P,name='r6look',dials={},dials_md5={},look=L.rsplit('=',1)[1],rule=q['rule'],rule_md5=q['rule_md5'],sides=[s for s in 'AB' if q[s]])
    for s in 'AB':
        if q[s]: c=D[s]['dials']['Ci']; open(c['path'],'wb').write(rd(q[s]['path'])); open(c['tab'],'wb').write(rd(q[s]['tab'])); assert (md(c['path']),md(c['tab']))==(c['md5'],c['tab_md5'])
        if q[s] and 'bank' in json.load(open(q[s]['tab'])):     # a painter by example: its module and bank go into the folder too
            t=json.load(open(q[s]['tab']))
            for k in ('module','bank'): b=f"{o}/{os.path.basename(t[k])}"; md(t[k])==t[k+'_md5'] or sys.exit(f'{k} has changed'); os.path.exists(b) or open(b,'wb').write(rd(t[k])); assert md(b)==t[k+'_md5']
        p=f'{o}/DIALS_{s}_r6look.json'; json.dump(D[s],open(p,'w'),indent=1); v['dials'][s]=p; v['dials_md5'][s]=md(p)
    json.dump(v,open(f'{F}/VERSION_r6look.json','w'),indent=1); print('r6look',md(f'{F}/VERSION_r6look.json'),'sides with the new look:',v['sides'])
if __name__=='__main__': main(*sys.argv[1:5])
