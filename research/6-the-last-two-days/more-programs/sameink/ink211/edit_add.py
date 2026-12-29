p='LABS/sameink/ink211/lay8.py'; s=open(p).read()
a="h=AL*h1+be*h2; a,b=S.slid(a,(h-h1).astype(f4)),S.slid(b,(h-h2).astype(f4));"; assert s.count(a)==1
s=s.replace(a,"h=AL*h1+be*h2; a,b=(S.slid(a,(h-h1).astype(f4)),S.slid(b,(h-h2).astype(f4))) if HS>0 else (a,b);").replace("HS=float(os.environ.get('HS',1.5))","HS=float(os.environ.get('HS',0))").replace("h1,h2=(G((np.clip(h,-3,3)*k).astype(f4),HS) for h,k in ((h1,k1),(h2,k2)));","h1,h2=(G((np.clip(h,-3,3)*k).astype(f4),HS or 1.) for h,k in ((h1,k1),(h2,k2)));"); open(p,'w').write(s); import ast; ast.parse(s); print('ok')
