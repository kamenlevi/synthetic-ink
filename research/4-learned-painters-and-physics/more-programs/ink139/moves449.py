"""lab ink139 moves449.py: the exact label move of each of the 39 windows of OPEN_449.tsv. 0139: OFFSET_0139.json where it holds the window; else its own line (offset.py) for that window. 0814: mesh 8.79 less the rest between the organisers' first and second registration of 2.399 um -> 9.362 um over the window, less .379 (cv2.resize's px centre), no constant (measured on 0139 only). Geometry only: no scan value, no label value."""
import sys, json, csv, numpy as np; sys.path.insert(0,'LABS/ink139/code'); import cause as C
O=json.load(open('LABS/ink139/out/OFFSET_0139.json')); W={w['win']:w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; H=.5-.5*1/((29690/7180)); c0=np.array(O['left_over_constant']); R={}
def rest(s,w): D=C.field(s)['D1' if s[:4]=='2025' and w['sample']=='PHerc0139' else 'D24']; y,x=w['y0']//20,w['x0']//20; return np.nanmedian(D[y:y+52,x:x+52],(0,1))
chk='a8_0139_PLACE_W04'; m=rest(W[chk]['seg'],W[chk]); print('check on a window on file:',(8.79-m[:2]+c0-H).round(2),O['windows'][chk]['dy'],O['windows'][chk]['dx'])
for r in csv.DictReader(open('LABS/checks/work/ext2/faint449/OPEN_449.tsv'),delimiter='\t'):
    n=r['window']; w=W[n]
    if n in O['windows']: q=O['windows'][n]; R[n]=dict(dy=q['dy'],dx=q['dx'],move=q['move'],how='OFFSET_0139.json'); continue
    if w['sample']=='PHerc0139': d=8.79-rest(w['seg'],w)[:2]+c0-H; how='same formula, this window'
    else:
        C.A9=C.aff('T0814_PLACE-to-PLACE-r1.json'); C.B9=C.T2('T0814_PLACE-to-PLACE-r2.json'); d=8.79-rest(w['seg'],w)[:2]-H; how='0814: mesh and r2 rest, no pictures'
    R[n]=dict(dy=round(float(d[0]),2),dx=round(float(d[1]),2),move=[int(round(d[0])),int(round(d[1]))],how=how); print(n,R[n])
json.dump(R,open('LABS/ink139/out/MOVES_449.json','w'),indent=1); import collections; print(len(R),collections.Counter(tuple(v['move']) for v in R.values()))
