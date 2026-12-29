"""lab p4build: full-label window list for (240)'s truth (lab p4method runs it). Per BUILD window: half, supervised share (all px / papyrus px), hand-ink share of supervised papyrus px, ALIGN result, full = supervised share of papyrus px >= .99.
"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); T9 = 'DISK/paris4_places'; B = json.load(open(f'{H}/BUILD.json'))
with open(f'{H}/P4_FULLLABEL.tsv', 'w') as f:
    f.write('win\tseg\thalf\tsup_all\tsup_pap\tink_of_sup_pap\talign\tfull\n')
    for w in B['windows']:
        d = f"{T9}/build/{w['seg']}/{w['win']}"; lab = np.load(f'{d}_lab.npy'); pap = np.unpackbits(np.load(f'{d}_pap.npy'), axis=-1).astype(bool); sup = (lab & 2) > 0; ink = (lab & 1) > 0
        sp = float(sup[pap].mean()); a = json.load(open(f"{H}/ALIGN_{w['seg']}.json"))['result']; isp = float(ink[sup & pap].mean()) if (sup & pap).any() else float('nan')
        f.write(f"{w['win']}\t{w['seg']}\t{w['half']}\t{sup.mean():.4f}\t{sp:.4f}\t{isp:.4f}\t{a}\t{int(sp >= .99 and a == 'PASS')}\n")
print('P4_FULLLABEL.tsv', __import__('hashlib').md5(open(f'{H}/P4_FULLLABEL.tsv', 'rb').read()).hexdigest())
