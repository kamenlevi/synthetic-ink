D='LABS/sameink/ink211/'
v=open(D+'lay7.py').read(); a="sh=SH.like(Ij,(int(wn[1]),int(wn[2]),int(wn[3])),r)"; assert v.count(a)==1
v=v.replace(a,"sh=SH.like(dil(R==1,2)&full,(int(wn[1]),int(wn[2]),int(wn[3])),r)").replace("os.environ.get('SIZE','1.05,1.6')","os.environ.get('SIZE','.85,1.35')"); open(D+'lay7.py','w').write(v); print('ok')
