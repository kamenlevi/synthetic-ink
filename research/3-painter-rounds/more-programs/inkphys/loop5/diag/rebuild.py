import re,hashlib,shutil
O='versions/filed_84d14307/'; m=lambda f: hashlib.md5(open(f,'rb').read()).hexdigest()
def undo(f,prs):
    s=open(f).read()
    for a,b in prs: assert s.count(b)==1,(f,s.count(b),b[:60]); s=s.replace(b,a)
    open(O+f,'w').write(s)
cap={}; p2=open('diag/patch2.py').read(); exec(p2[p2.index("sub('reh.py'"):],dict(sub=lambda f,p: cap.__setitem__(f,p)))
undo('reh.py',cap['reh.py'])
h=[(a.replace("within .02 (taken over);","real-only cells on GPU and CPU within .02 (taken over);"),b if b!="within .02;" else "real-only cells on GPU and CPU within .02;") for a,b in cap['the test page.head.md']]
undo('the test page.head.md',[("- **Once:** round final1, one FINAL.json.", "- **Once,** and only through the chain: `WHICH=FINAL ./loop.sh final1 410000 411200 v4ro1`, one FINAL.json."),("## Words\n", "**Quoted beside the word:** how many real and painted letters bal.py dropped because no partner mask fitted (the checker).\n## Words\n")]+h)
undo('loop.sh',[("_paint_${v}_$h.log 8 paint","_paint_${v}_$h.log 10 paint")])
s=open('final.py').read(); a=s.index("        d = [np.load(t['X'])"); b=s.index("    R = {}\n"); s=s[:a]+s[b:]
for x,y in (("    dropped = {}\n",""),("dict(dropped_by_bal=dropped, painter=v,","dict(painter=v,"),("print('letters dropped by bal.py:', dropped); ","")): assert s.count(x)==1,x; s=s.replace(x,y)
open(O+'final.py','w').write(s); shutil.copy(O+'b/device.py',O+'device.py')
L=re.findall(r'^- (\S+) [0-9a-f]{32}$',open('the test page').read(),re.M); ch=('final.py','reh.py','loop.sh','device.py')
open(O+'the test page','w').write(open(O+'the test page.head.md').read()+'## Files (md5); final.py checks them all\n'+''.join(f'- {f} {m(O+f if f in ch else f)}\n' for f in L)); print(m(O+'the test page'))
