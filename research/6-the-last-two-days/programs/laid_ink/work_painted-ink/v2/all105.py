"""all105.py : the picture of all places: answers, outlines, names, counts -> figures/all_places.npz and all_places.json"""
import numpy as np,json
P='LABS/PUBLISH_DEC/painted-ink/figures/';D='LABS/PUBLISH_DEC/work_painted-ink/v2/rerun/same/';w=np.load('DISK/Prizes/OWNINK/BANK7/D.npz')['win'];h=np.load(D+'hosts.npz');hw,hr=h['where'],h['roll']
N={k:json.load(open(f'DISK/Prizes/atra9/{k}/names.json')) for k in ('y139a','new139up','new0841a','new0009b','new0009b2')};ban=set(json.load(open('LABS/checks/work/ext2c/keep/LIST_e1a.json')))
def nm(s):p,i,y,x=str(s).split('|');n=N[p][int(i)];assert str(s) not in ban;return dict(segment=n['seg'],y=n.get('Y',n['y0'])+int(y),x=n.get('X',n['x0'])+int(x))
A=[];M=[];R=[];V=[]
for q in ('0139','0009B'):
    z=np.load(f'{D}s3-{q}.npz');n=len(z['mask']);Y=np.load(f'{D}s3-{q}_out.npy').reshape(5,n,96,96);H=hw[hr==q];m=z['mask'][:,16:112,16:112];v=np.array([[float(Y[a,j][m[j]].mean()) for a in (0,1,3)] for j in range(n)])
    for j in np.argsort(-v[:,0],kind='stable'):
        V.append(v[j]);i,a,_=z['info'][j];A.append(Y[[0,1,3],j]);M.append(m[j]);R.append(dict(scroll='PHerc'+q,row=int(j),real_stroke=nm(w[i]),new_place=nm(H[a]),ink_from=[nm(p) for p in str(z['patches'][j]).split('+')],mean_answer=dict(real=round(v[j,0],3),ours=round(v[j,1],3),without_ink=round(v[j,2],3)),seen=[bool(b) for b in v[j]>.5]))
V=np.array(V);s=np.array([r['scroll'] for r in R]);c={k:dict(places=int(i.sum()),real=int((V[i,0]>.5).sum()),ours=int((V[i,1]>.5).sum()),without_ink=int((V[i,2]>.5).sum())) for k,i in (('all',s!=''),('0139',s=='PHerc0139'),('0009B',s=='PHerc0009B'))}
print(c,'both seen',int(((V[:,0]>.5)&(V[:,1]>.5)).sum()),'only real',int(((V[:,0]>.5)&(V[:,1]<=.5)).sum()),'only ours',int(((V[:,0]<=.5)&(V[:,1]>.5)).sum()),'nearest to .5',np.sort(np.abs(V-.5).ravel())[:3])
np.savez_compressed(P+'all_places.npz',answer=np.clip(np.rint(np.array(A)*255),0,255).astype(np.uint8),outline=np.array(M))
json.dump({"what":"every place of the test, in the order of all_places.png: 160 px crops in px of 9.362 um on the segment's coarse render; the picture shows the inner 96 px","seen":"a stroke counts as seen if the model's mean answer inside the outline is above .5","counts":c,"licence":"scans and ink maps: Vesuvius Challenge open data, CC BY-NC 4.0. The outlines come from public ink maps made by ink networks, not drawn by a person","rows":R},open(P+'all_places.json','w'),indent=None,separators=(',',':'))
