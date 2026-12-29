import sys; sys.path.insert(0,'LABS/ink139/code'); from s3 import *
s='PHerc0139/segments/PLACE-w056_2026011514/'
for k,z in ls(s,'/'):
    print(k,z)
    if z=='dir':
        for a,b in ls(k,'/'):
            print('   ',a[len(s):],b)
            if b=='dir':
                for c,d in ls(a,'/')[:12]: print('        ',c[len(a):],d)
print(ls('PHerc0139/transforms/')[:40])
