import os,re,collections
bad=re.compile(r'valid1667|holdout|heldout|_h1$|_h2$|h1_harness|eyeset|KEYS_|LIST_ec5|LIST_153|LIST_070|TEST-OOS|bench-held',re.I)
C=collections.Counter(); none=[]; hits=[]; B=collections.defaultdict(list); nT=0
for root in ('LABS/','LABS/first_painters/'):
    for d,ds,fs in os.walk(root):
        ds[:]=[x for x in ds if not bad.search(x) and not x.startswith('r3-pv4ro1') and x!='v4ro1' and not os.path.islink(os.path.join(d,x)) and x not in('__pycache__','.git','.venv')]
        for f in fs:
            p=os.path.join(d,f)
            if bad.search(f) or os.path.islink(p) or f=='BOARD': continue
            if f.startswith('VIEWS_') and f.endswith('.json'):
                n=os.path.getsize(p)
                with open(p,'rb') as h: a=h.read(3000); h.seek(max(0,n-6000)); b=h.read()
                m=re.findall(rb'"k0":\s*(\d+),\s*"k1":\s*(\d+)',a+b)
                if m: C[tuple(map(int,m[0]))]+=1
                else: none.append(p)
            elif f.endswith(('.sh','.py','.zsh','.log','.md','.out')) and os.path.getsize(p)<3e6:
                nT+=1
                for i,l in enumerate(open(p,errors='ignore'),1):
                    for m in re.finditer(r'(?<![\w.,-])([1-9]\d{5})(?![\d.\w])',l):
                        v=int(m[1])
                        if v>=101000 and re.search(r'\bk\b|_views|K0|k0|range\(|--k',l): B[v//100000].append((v,f'{os.path.relpath(p,"LABS/")}:{i}:{l.strip()[:130]}'))
print('text files read',nT); print('k blocks',sorted(C.items())); print('no k0 found',len(none),none[:8]); 
for h in sorted(B):
    fs=collections.OrderedDict((x[1].split(':')[0],x) for x in B[h]); print('==',h*100000,len(B[h]),'mentions in',len(fs),'files')
    for x in list(fs.values())[:7]: print('   ',x)
