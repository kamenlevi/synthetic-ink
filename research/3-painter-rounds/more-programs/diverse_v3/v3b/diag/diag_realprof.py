"""diag_realprof.py (lab diverse, DIAGNOSTIC): real training-half letters' depth profile on their own filed frame s, own - NEAR1, all 12 offsets; as in variety.load_real. P4B for side A, P4A for side B."""
import json, numpy as np
for h,f in (('P4B','p4mirror/big/T_P4_VC_P4B.json'),('P4A','fe3host/out/T_P4_VC_P4A.json')):
    J=json.load(open(f)); print(h,type(J).__name__,list(J)[:12] if isinstance(J,dict) else len(J))
    L=J if isinstance(J,list) else next(v for k,v in J.items() if isinstance(v,list) and len(v)>500)
    o=L[0]; print(len(L),{k:str(v)[:70] for k,v in o.items()})
    for k in ('depth','pl_depth','edge','pl_edge'):
        X=np.array([x[k] if x.get(k) is not None else [np.nan]*len(o[k]) for x in L],float); print(k,'mean',np.round(np.nanmean(X,0),4),'sd',np.round(np.nanstd(X,0),4))
    for k in ('dose','pl_dose'): X=np.array([np.nan if x.get(k) is None else x[k] for x in L],float); print(k,np.nanmean(X).round(4),np.nanstd(X).round(4))
    s=np.array([x['s'] for x in L if x.get('s') is not None],float); print('s pct',np.percentile(s,[1,5,25,50,75,95,99]))
