"""how much of each piece holds scanned papyrus, from the public file LISTING alone (names and sizes; no file is fetched). A chunk is 128 x 128 px; the store leaves out empty chunks if it was written that way; otherwise sizes are all equal and tell nothing, and I say so"""
import json, sys, re; sys.path.insert(0, '.'); from zmeta import *; from concurrent.futures import ThreadPoolExecutor
def keys(prefix):
    out, tok = [], None
    while True:
        p, k, tok = ls(prefix, delim='', tok=tok); out += k
        if not tok: return out
def one(a):
    sc, seg, n, sh, l = a; z = f'{sc}/segments/{seg}/surface-volumes/{n}/{l}/'; K = [k for k, _ in keys(z) if not k.endswith('.zarray')]; H, X = [-(-(-(-d // 2 ** l)) // 128) for d in sh[-2:]]; return sc, seg, n, l, len(K), H * X
if __name__ == '__main__':
    W = json.load(open('all.json')); job = []
    for w in W:
        for n, sh in (w.get('sv') or {}).items():
            if sh and w['scroll'] in ('PHerc0139', 'PHerc0814', 'PHerc0500P2') and n.startswith('9.362') and '-t2' not in n: job.append((w['scroll'], w['seg'], n, sh, 1))
            if sh and w['scroll'] == 'PHercParis4' and n.startswith('2.4um'): job.append((w['scroll'], w['seg'], n, sh, 4))
    print(len(job), 'pieces'); 
    with ThreadPoolExecutor(8) as ex: R = list(ex.map(one, job))
    json.dump(R, open('cover.json', 'w')); from collections import defaultdict; D = defaultdict(lambda: [0, 0, 0])
    for sc, seg, n, l, k, t in R: D[sc][0] += 1; D[sc][1] += k; D[sc][2] += t
    print({s: (v[0], f'{v[1]} of {v[2]} chunks there, {v[1] / v[2]:.0%}') for s, v in D.items()})
