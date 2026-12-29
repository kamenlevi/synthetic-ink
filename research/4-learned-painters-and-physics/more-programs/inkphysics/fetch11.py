"""fetch11.py: the LIST of patches of the public 2.4 um scan of PHerc 0139 (skin11.py cut fetches them one by one and deletes each after use) for more real strokes on windings the FINAL net never met (tonight's strokes of form3: picked by their faces, not by any net's answer), at most two a window, for the test page. -> out/SKIN_PLACES.json (the nine old places and these)"""
import sys,os,json,time; sys.argv=['x','none_']; sys.path.insert(0,'LABS/inkphysics/code'); import numpy as np,form3 as F,form4 as A,patch as P,pub,skin11 as S
H=F.H; W=json.load(open(f'{H}/out/OPEN_WINDOWS.json')); z=np.load(F.FI_); at,M=z['at'],z['m']; t=time.time(); L=S.old_places(); have={(l[5],l[6]) for l in L}; by={}
for o in np.argsort([-(m&A.BOX).sum() for m in M],kind='stable'):
    wd,i,y,x=(int(c) for c in at[o][:4]); w=W[i]; assert F.WD[w[0]]==wd          # at: winding, window, y, x of the stroke, then of its target, then of its bare partner
    if (w[5],int(w[6])) in have or F.WD[w[0]] not in F.NEVER: continue
    q=by.setdefault(i,[])
    if len(q)<2 and all(max(abs(y-a),abs(x-b))>=110 for a,b,_ in q): q.append((y,x,int((M[o]&A.BOX).sum())))
new=[[W[i][0],int(W[i][1]),int(W[i][2]),y+16,x+16,W[i][5],int(W[i][6])] for i in by for y,x,_ in by[i]]; print(len(new),'new places on',len(by),'windows, ink px',[c for i in by for _,_,c in by[i]],flush=True)
json.dump(L+new,open(f'{H}/out/SKIN_PLACES.json','w')); print('DONE',len(L+new),'places on',len({(l[5],l[6]) for l in L+new}),'windows')
