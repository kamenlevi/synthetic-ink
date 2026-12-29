import re,torch
s=open('LABS/redteam/gpu/ftr.py').read(); ns={}; exec(s[s.index('def weigh'):s.index('def limit')],ns); w=ns['weigh']; g=torch.Generator().manual_seed(0); y=torch.randint(0,3,(32,40,40),generator=g); y[16:]=2; y[16::2,:9,:9]=1; y[16::2,20:29,20:29]=0; y[17::2,:9,:9]=0; y[17::2,20:29,20:29]=1; i,b=(y==1).float(),(y==0).float(); b[:16]=1-i[:16]
for a in ('DVA4.BASE','DVA4.TWIN','DVA4.NONE','DVA4.PUB'):
    I,B=w(a,i.clone()[:16] if a.endswith('PUB') else i.clone(),b.clone()[:16] if a.endswith('PUB') else b.clone()); print(a,'painted share of the ink half %.4f, twins share of the blank half %.4f'%((I[16:].sum()/I.sum()).item(),(B[16:].sum()/B.sum()).item()))
