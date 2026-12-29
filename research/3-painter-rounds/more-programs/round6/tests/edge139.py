"""edge139.py SIDE: what lab match's DRAFT 0139 table really paints, by distance from the stroke's edge and by layer, on r6whole's painted strokes (real papyrus, made-up strengths, six windows). To lay beside lab ink0211's READ1 (real 0139 ink) and lab fine's layers. No reader, no letter's score. Draws k 920100-920139."""
import sys; side=sys.argv[1]; src=open('LABS/round6/tests/small.py').read(); exec(src.split("sys.path.insert(0,H); import dose")[0].split("def run(M,D,ks")[0]+"def run(M,D,ks"+src.split("def run(M,D,ks")[1].split("import gc")[0]+"import gc\n"); M=f'{H}/tables/v9f'
for nm,tab in (('0139 table',f'{M}/INK139_{side}.json'),('Paris 4 table, version 9',f'{M}/INK_{side}.json')):
    D=dict(D5['r5page'],Pg=dict(D5['r5page']['Pg'],whole=[1500,12500]),Ci=dict(path=f'{M}/clearink_v9.py',md5=md(f'{M}/clearink_v9.py'),tab=tab,tab_md5=md(tab))); E=run(N,D,range(920100,920120)); S={}; Z=[]
    for z,e in E:
        for K,dd in ((e['Ka'],e['Ea']),(e['Kb'],e['Eb'])):
            q=cv2.distanceTransform(K.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)-cv2.distanceTransform((~K).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE); g=dd[4:9].astype(float).mean(0); rg=(q<=-5)&(q>-16); g=g-g[rg].mean();          # lab ink0211's ruler: layers 4-8, minus the ring 5 to 16 px outside
            Z.append(dd[:,q>=18].astype(float).mean(1)) if (q>=18).any() else None
            for a,b in ((-12,-8),(-8,-5),(-5,-2),(0,2),(2,4),(4,6),(6,9),(9,13),(13,18),(18,99)): m=(q>a)&(q<=b); S.setdefault((a,b),[]).append((g[m].sum(),m.sum()))
    print(f"{side} {nm} {md(tab)[:8]}: grey added, layers 4-8 minus the ring 5 to 16 px outside, by px inside the edge:",{f'{a}..{b}':round(float(sum(x for x,_ in v)/max(sum(n for _,n in v),1)),1) for (a,b),v in S.items()}); print(f"{side}    18 px or more inside, by layer:",np.mean(Z,0).round(1).tolist())
