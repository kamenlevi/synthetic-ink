"""lab sim: report-only view of the C1 runs that exist so far (per cell: s +- se at each checkpoint, the published gain beside it). NO outcome, NO rule:
"""
import sys, glob, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analyze as AN
def main():
    rd = sys.argv[1]; T = AN.calib(); fs = sorted(glob.glob(f'{rd}/SIM__*__n1200.json')); cks = sorted({int(k) for f in fs for k in json.load(open(f))['gains']})
    print(f'PARTIAL VIEW, report-only, no judgement: {len(fs)} of 36 runs (dose 18, gate4 12, swap 6); checkpoints {cks}')
    for c in AN.CELLS | AN.CELLS_SWAP:
        R = {ck: AN.load(rd, ck) for ck in cks}; runs = {ck: AN.runs_of(R[ck], c) for ck in cks}
        if not runs[cks[-1]]: print(f'  {c:6s}: no runs yet'); continue
        t = T[c]; row = ' | '.join(f'{ck}: {AN.stat(runs[ck], B=500)[0]:+.4f} +- {AN.stat(runs[ck], B=500)[1]:.4f}' for ck in cks)
        print(f'  {c:6s} ({len(runs[cks[-1]])} runs) | published {t["gain"]:+.3f} {t["word"]:24s} | {row}')
    sec = [json.load(open(f))['sec_train'] + json.load(open(f))['sec_eval'] for f in fs]; wl = sorted({round(json.load(open(f))['sec_world']) for f in fs})
    if sec: print(f'  speed: a run {np.median(sec) / 60:.1f} min median ({min(sec) / 60:.1f}-{max(sec) / 60:.1f}); cell loads {wl} s')
if __name__ == '__main__': main()
