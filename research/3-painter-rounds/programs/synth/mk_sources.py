"""Match every [8-hex] code cited in the two outputs to a file by md5. Text files only, closed names pruned."""
import re,os,hashlib,sys
B='LABS/'; S=B+'labs/synth/'
want=set()
for f in ('EVIDENCE.md','CANDIDATES_R5_IDEAS.md'):
    want|=set(re.findall(r'\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{8}\b',open(S+f).read()))
    want|={c for g in re.findall(r'\[([0-9a-f, ]+)\]',open(S+f).read()) for c in re.findall(r'[0-9a-f]{8}',g)}
bad=re.compile(r'LIST_ec5|LIST_153|LIST_070|TEST-OOS|KEYS_O73e|valid1667|heldout|holdout|_h1$|_h2$|h1_harness|^eyeset_|^synth$',re.I)
hit={}
roots=[S+'linegap',B+'labs',B+'LAB_SCALE_0211',B+'first_painters/data/teach']
for r in roots:
    for d,ds,fs in os.walk(r):
        ds[:]=[x for x in ds if not bad.search(x) and not x.startswith('.')]
        for x in fs:
            if bad.search(x) or not x.endswith(('.md','.txt','.log','.json')): continue
            p=os.path.join(d,x)
            try:
                if os.path.getsize(p)>3e6: continue
                h=hashlib.md5(open(p,'rb').read()).hexdigest()
            except OSError: continue
            if h[:8] in want: hit.setdefault(h[:8],[]).append((h,p))
for p in (B+'first_painters/loop/ft/first/FIRST_LOOK.json',B+'first_painters/loop/ft/clear/CLEAR_FIRST.json'):          # posted by the painter lab 23:03:44; the rest of loop/ft is never walked
    h=hashlib.md5(open(p,'rb').read()).hexdigest(); hit.setdefault(h[:8],[]).append((h,p)) if h[:8] in want else None
with open(S+'SOURCES.tsv','w') as o:
    o.write('code\tmd5\tpath\n')
    for k in sorted(hit):
        for h,p in hit[k]: o.write(f'{k}\t{h}\t{p}\n')
print('cited',len(want),'found',len(hit),'MISSING',sorted(want-set(hit)))
