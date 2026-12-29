"""lab ink139 cmptab.py: how much stronger the paint got, same 60 test hosts a side. INK139c = lab match's old tables as painted in its own MK139_<s>.txt"""
import numpy as np,json,re; H='LABS/ink139'; r=lambda v,n: ' '.join(f'{x:+.{n}f}' for x in v)
for s in 'AB':
    p={v:np.load(f'{H}/out/PAINT_{v}_{s}.npz') for v in ('MOVED','LIE')}; assert (p['MOVED']['hosts']==p['LIE']['hosts']).all(); m={v:q['o'].mean(0) for v,q in p.items()}
    old=[re.findall(r'\| ([+-][\d.]+) (?:in|OUT)',l) for l in open(f'LABS/match/out/MK139_{s}.txt') if re.match(r' *\d+ \|',l)]; m['INK139c']=np.array(old,float).T
    for v in ('INK139c','LIE','MOVED'): print(s,f'{v:8s} bright 0-16',r(m[v][0],1),'| 4-7 %.2f 8-9 %.2f 3-10 %.2f'%(m[v][0][4:8].mean(),m[v][0][8:10].mean(),m[v][0][3:11].mean()),'| FINE 3-9',r(m[v][1][3:10],3))
