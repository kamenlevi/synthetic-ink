import json, hashlib, os, numpy as np
D='DISK/Prizes/ENDLESS/made139b'; H='LABS/endless'
def m(p):
    h=hashlib.md5(); f=open(p,'rb')
    for c in iter(lambda:f.read(1<<24),b''): h.update(c)
    return h.hexdigest()
z=np.load(D+'/WHAT.npz'); a=z['area']; g=a>0; b=np.load(H+'/BANK_0139.npz'); drop=np.load(H+'/out/DROP_0139.npy'); good=~np.isin(np.arange(213),drop); assert not np.isin(z['don'][g],drop).any(); px=int((b['sd'][good]<=0).sum())
s=json.load(open(D+'/SOURCE.json')); s.update(name='made139b', what='600 crops of 256 px of 0139 bare papyrus with 1,653 made letters (new outlines, pieces of real 0139 ink, raw grey); twin = the same crop, bare pieces in the same outlines, called bare; all else 255. soft FALSE. Slots M and T together. THIS MAC ONLY: OURREADER-M and v9, never OURREADER-F, v10, v12; nothing taught with it is scored on 0139.', source='public scan and public ink labels of PHerc0139, 22 windows; labels moved onto the ink; 198 cuts (15 cuts of 5 marks over 60,000 px left out)', seed=970000, windows=sorted(set(b['wins'].astype(str).tolist())), left_out=drop.tolist(), ink_px_laid=int(a[g].sum()), equal_cuts=142, pieces_an_outline=round(float(g.sum()/z['n'].sum()),1), px_a_piece=int(a[g].mean()), permission=open(H+'/GO_FOOD139.txt').read()[:300], md5={f:m(f'{D}/{f}') for f in sorted(os.listdir(D)) if f not in('INFO.json','SOURCE.json')}); json.dump(s,open(D+'/INFO.json','w'),indent=1); print(m(D+'/INFO.json'), {k:s[k] for k in ('ink_px_laid','pieces_an_outline','px_a_piece','code','letters')})
