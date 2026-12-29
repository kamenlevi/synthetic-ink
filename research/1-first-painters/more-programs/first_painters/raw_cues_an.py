import json,numpy as np,collections
from scipy.stats import rankdata
R='LABS/first_painters/'; SC=R+'logs/'
auc=lambda p,n:(rankdata(np.r_[p,n])[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)); N=['bp','EB','eg','hp_slope','hp_lvl','dm']; D={}
for f,o in (('base','base2'),('bmfm','bmfm'),('bmfmtf','bmfmtf')):
    J=json.load(open(SC+f'rawcue_{f}.json')); Q=json.load(open(R+f'data/obs_dev/dev3_v07dev_{o}.json')); D[f]=J['rows']; print('##',f,'crops == obs run:',J['md5']==Q['crop_set']['crop_bytes_md5'])
    P=Q['observers']['argus3_probe']; print('   RvS unrounded',{s:round(P[s]['real_vs_syn_auc'],4) for s in('faint','mid','strong')})
    for st in('faint','mid','strong'):
        g=lambda k,fo=None:np.array([r['cue'] for r in J['rows'] if r['kind']==k and r['st']==st and (fo is None or r['fold']==fo)]); out=[]
        sy,re=g('synth'),g('real'); sy,re=sy[np.isfinite(sy).all(1)],re[np.isfinite(re).all(1)]
        for i,n in enumerate(N):
            rng=np.random.default_rng(0); a=auc(re[:,i],sy[:,i]); b=[auc(re[rng.integers(len(re),size=len(re)),i],sy[rng.integers(len(sy),size=len(sy)),i]) for _ in range(500)]
            ff=[]
            for fo in(0,1):
                x,y=g('real',fo),g('synth',fo); x,y=x[np.isfinite(x).all(1)],y[np.isfinite(y).all(1)]; ff.append(round(float(auc(x[:,i],y[:,i])),2) if len(x) and len(y) else None)
            out.append(f"{n} {a:.3f} {ff}")
        print('  ',st,' | '.join(out))
g=lambda f:sorted((r['uid'],r['ci'],tuple(r['cue'])) for r in D[f] if r['kind']=='synth' and r['st']=='strong'); h=lambda f:str(g(f)); print('strong synth cue rows identical base/bmfm:',h('base')==h('bmfm'))
items=json.load(open(R+'data/cbank/c3all_pm/INDEX.json'))['items']; rng=np.random.default_rng(0); eff=lambda x:1/sum((c/len(x))**2 for c in collections.Counter(x).values())
for f in('base','bmfm'):
    J=json.load(open(R+f'logs/surf_check_{f}.json'))
    for st in('faint','mid','strong'):
        u={r['uid']:r['src'] for r in J['rows'] if r['st']==st}; s=list(u.values()); pool=[i['name'] for i in items if i['strength']==st]; print(f,st,'units',len(s),'eff %.0f uniform %.0f'%(eff(s),np.mean([eff(list(rng.choice(pool,len(s)))) for _ in range(300)])),'OOR %.4f'%(sum(r['lo_none']+r['hi_none'] for r in J['rows'] if r['st']==st)/sum(r['n'] for r in J['rows'] if r['st']==st)))
