"""ruler_sum.py: lab fine's ruler on round 6's paint, summed up. Beside every count stands what UNTOUCHED BARE papyrus scores on the same letters (the row's real - near interval holds 0), because a count alone proves little (lab ink0211 02:18). Then brightness by layer. Reads logs/ruler_<n>_<side>.txt."""
import re, sys, os
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); N=r'([+-]?(?:\d+\.\d+|nan)) \[([+-]?(?:\d+\.\d+|nan)), ([+-]?(?:\d+\.\d+|nan))\]'
for s in 'AB':
    for n in ('p4','mix'):
        f=f'{H}/logs/ruler_{n}_{s}.txt'
        if not os.path.exists(f) or 'side '+s not in open(f).read(): print(s,n,'not measured'); continue
        L=open(f).read().splitlines(); P=[l for l in L if re.search(r'\| (OK|GAP)$',l)]; q=[[tuple(map(float,m)) for m in re.findall(N,l)] for l in P]; assert all(len(x)==3 for x in q)
        ok=lambda i,rows: sum(x[i][1]<=0<=x[i][2] for x in rows); star=[x for x,l in zip(q,P) if l.startswith('*')]
        print(f'{s} {n}: rows OK: paint {ok(2,q)}, bare papyrus {ok(0,q)} of {len(q)}; only rows where real ink differs from bare: paint {ok(2,star)}, bare {ok(0,star)} of {len(star)}')
        for l in L:
            m=re.match(r'\s*(\d+) \| ',l)
            if m and 4<=int(m[1])<=14: v=re.findall(N,l); print(f'   layer {int(m[1]):2d} brightness real {v[0][0]} paint {v[1][0]} gap {v[2][0]} [{v[2][1]}, {v[2][2]}] | fine real {v[3][0]} paint {v[4][0]} gap {v[5][0]} [{v[5][1]}, {v[5][2]}]')
