D='LABS/sameink/ink211/'
t=open(D+'lay5.py').read(); a=t.index("def prep4("); b=t.index("def pick(T,u,at):"); q=t[a:b]
o="A=S.slid(A,((t-1)*h*ok).astype(f4))"; assert q.count(o)==1
q=q.replace(o,"A=S.slid(A,G(((t-1)*h*ok).astype(f4),HR)*1.5) if HR>0 else A          # smoothly: a shift that jumps from px to px tears neighbouring layers apart (farlook.py: .45 at home, .32 so)")
t=t[:a]+"HR=float(os.environ.get('HR',0))\n"+q+t[b:]
# prep2's own roughening likewise off when HR is 0
p="if n<2 and RG:"; assert t.count(p)==1; t=t.replace(p,"if n<2 and RG and HR>0:")
i=t.index("HR=float("); t="".join([t[:t.index("def prep2(")],"HR=float(os.environ.get('HR',0))\n",t[t.index("def prep2("):i],t[t.index("\n",i)+1:]])
open(D+'lay5.py','w').write(t)
v=open(D+'lay7.py').read(); w="if len(a)>200 and len(b_)>200:"; assert v.count(w)==1; v=v.replace(w,"if len(a)>200 and len(b_)>200 and M5.HR>0:"); open(D+'lay7.py','w').write(v)
import ast; ast.parse(t); ast.parse(v); print('ok')
