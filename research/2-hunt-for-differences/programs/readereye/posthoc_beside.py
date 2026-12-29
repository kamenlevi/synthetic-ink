# POST-HOC, BESIDE, NO WORD (after the one reading): (1) ink-only ratio (paint - BARE)/(MOVED - PLACM); (2) descriptor table OWN, BARE offset, OWN - BARE ("real net of the region offset"), X - BARE
import sys; sys.argv=['x']; sys.path.insert(0,'.'); import lines_readereye as L, r_lines as RL; np=L.np
Z,mt=L.load('RE'); rd=sorted(Z); z0=Z[rd[0]]; todo=z0['todo']; VERS=list(z0['vers']); IGV=list(z0['igv']); PN=mt[rd[0]]['pn']; DN=mt[rd[0]]['dn']
_,_,zi,place,half=L.R.load(); kp=np.zeros(len(place),bool); kp[todo]=True
SC=np.stack([Z[r]['SC'] for r in rd]).mean(0); PA=np.stack([Z[r]['PA'] for r in rd]).mean(0)
f=dict(SCORE=lambda v: SC[VERS.index(v)]-SC[0], FULL=lambda v: PA[IGV.index(v),:,0])
print('POST-HOC beside, no word: ink-only ratio (paint - BARE) / (MOVED - PLACM), readers averaged, 95 % place bootstrap (seed 196)')
for nm,g in f.items():
    for a in ('FS','FM','FE'):
        r,lo,hi,n,npl=RL.boot_ratio(g(a)[kp], (g('MOVED')-g('PLACM'))[kp], place[kp]); print(f'  [{nm}] {a}: {r:.2f} [{lo:.2f}, {hi:.2f}] ({n} hosts)')
    for a in ('PLACM',):
        r,lo,hi,n,npl=RL.boot_ratio(g(a)[kp], g('MOVED')[kp], place[kp]); print(f'  [{nm}] PLACM share of MOVED - BARE: {r:.2f} [{lo:.2f}, {hi:.2f}]')
DS=z0['DS']; B=DS[0]
print('DESCRIPTORS (reader-free, 280 hosts, place bootstrap 99 %): OWN (letter vs its own ring) | BARE (host K-region vs host ring: the region offset) | OWN - BARE (real ink net of the offset) | FS / FM / FE - BARE (paint added)')
for j,d in enumerate(DN):
    if d=='WIDTH': continue
    o=L.boot(DS[VERS.index('OWN')][kp][:,j],place[kp]); b=L.boot(B[kp][:,j],place[kp]); ob=L.boot((DS[VERS.index('OWN')]-B)[kp][:,j],place[kp])
    ps=' '.join(f'{a} {np.nanmean((DS[VERS.index(a)]-B)[kp][:,j]):+.3f}' for a in ('FS','FM','FE','MOVED','PLACM'))
    print(f'  {d:16s} OWN {o[0][0]:+.3f} | BARE {b[0][0]:+.3f} | OWN-BARE {ob[0][0]:+.3f} [{ob[1][0]:+.3f}, {ob[2][0]:+.3f}] | {ps}')
