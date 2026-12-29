"""lab inkphys loop5/reh.py: the full-size rehearsal of revision 5 (mock6), real letters at even places only, read once. Stand-ins = the same letters turned by 180 degrees: 'same' = nothing else done, 'near' = half of them with a 3 px cut.
PASS only if all five hold: (1) every control passes in all 8 cells; (2) every device check passes; (3) near is told from real in all 8 cells: above the real-against-real interval or above .50 beyond noise, before the bias guard; (4) same reads NOT REACHED in no cell; (5) same minus near lies wholly below 0 in all 8 cells.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *; import round as RD, final as F
CODE = ('common.py', 'feat.py', 'bal.py', 'fit.py', 'cnn3.py', 'fitcnn.py', 'PRE.pt', 'read.py', 'round.py', 'device.py')          # every file that makes or reads a score; final.py refuses to start if one of them has changed since
def judge(J):
    """the five conditions on a reading's json; (name, holds) each"""
    if J.get('WORD') == 'NO WORD (control)': return [('1 controls', False)]
    q = lambda v: {k: c for k, c in J['cells'].items() if k.startswith(v + ' | ') and 'word' in c}; n, s, d = q('near'), q('same'), J.get('ON_minus_OFF', {}); told = lambda c: c['auc'] > c['real_vs_real'][1] or c['auc'] - 2.73 * c['se'] > .5
    return [('1 controls', len(J['controls']) == 8 and all(c['c1'] and c['c2'] for c in J['controls'].values())), ('2 device', bool(J['device']) and set(J['device'].values()) == {'PASS'}), ('3 near is told from real', len(n) == 8 and all(told(c) for c in n.values())), ('4 same is not', len(s) == 8 and all(c['word'] != 'NOT REACHED' for c in s.values())), ('5 same below near', len(d) == 8 and all(x['hi'] < 0 for x in d.values()))]
def main():
    D = f'{HERE}/mock6'; fo = f'{D}/REHEARSAL.json'; os.path.exists(fo) and stop('exists: once'); print(F.scored_by(D, ['near', 'same']), 'score and feature files from the code on disk'); RD.read('mock6', ['near', 'same']); fr = f'{D}/READ_near_same.json'; C = judge(json.load(open(fr))); [print(' ', a, 'holds' if b else 'FAILS') for a, b in C]; w = 'PASS' if all(b for _, b in C) else 'FAIL'
    json.dump(dict(WORD=w, conditions=dict(C), reading=md5f(fr), code={k: md5f(f'{HERE}/{k}') for k in CODE}, reh=md5f(os.path.abspath(__file__))), open(fo, 'x'), indent=1); print('REHEARSAL', w, fo, md5f(fo))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); main()
