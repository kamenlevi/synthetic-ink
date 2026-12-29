"""
P4A decides on ALL its odd places; the same scores are read again without the 55 windows of TOUCHED_ODD_P4A.tsv. If that read gives the opposite definite word, P4A reads 'CONTRADICTED: not decided' and goes back to the judge; CANNOT TELL is no contradiction. P4B decides on all its odd places.
FINAL REACHED = REACHED on both halves; NOT REACHED = on either half; else CANNOT TELL. Controls and guards are those of every round (round.py read), run on these letters.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *; import round as RD
TOUCHED = 'LABS/inkphys/loop/TOUCHED_ODD_P4A.tsv'
def half_word(J, h):
    """the filed rule on one half's cells; None = a control failed"""
    q = [c['word'] for k, c in J['cells'].items() if k.split(' | ')[1].split()[0] == h and 'word' in c]; return None if J.get('WORD') == 'NO WORD (control)' else 'NOT REACHED' if 'NOT REACHED' in q else 'REACHED' if len(q) == 4 and set(q) == {'REACHED'} else 'CANNOT TELL'
def p4a(al, wo): return 'NO WORD (control)' if al is None else 'CONTRADICTED: not decided' if {al, wo} == {'REACHED', 'NOT REACHED'} else al
def final(a, b): return 'NO WORD (control)' if 'NO WORD (control)' in (a, b) or b is None else 'NOT DECIDED (P4A contradicted)' if a.startswith('CONTRA') else 'NOT REACHED' if 'NOT REACHED' in (a, b) else 'REACHED' if a == b == 'REACHED' else 'CANNOT TELL'
def main(rd, v):
    allow_final('FINAL'); L = open(f'{HERE}/FINAL_ALLOWED.txt').read(); '[the judge]' in L and 'ODD PLACES MAY BE OPENED' in L and v in L or stop("FINAL_ALLOWED.txt lacks the judge's line with this painter"); D = f'{HERE}/{rd}'; fo = f'{D}/FINAL.json'; os.path.exists(fo) and stop('exists: once')
    T = table(); md5f(TOUCHED).startswith('e6608114') or stop('touched list'); tw = {l.split('\t')[0] for l in open(TOUCHED).read().splitlines()[1:]}; len(tw) == 55 or stop('55 windows expected')
    for h in ('P4A', 'P4B'):
        w = np.load(f'{D}/F_REAL_{h}.npz')['win'].tolist(); all(T[x][2] == 'FINAL' and T[x][0] == h for x in w) or stop('letters of other places'); print(h, 'real letters at odd places', len(w), 'places', len({T[x][1] for x in w}), f'| in the 55 touched windows {sum(x in tw for x in w)} (filed count of touched letters: 389)' if h == 'P4A' else '')
    R = {}
    for tag, hs, dr in (('_ALL', ('P4A', 'P4B'), ()), ('_P4A_WITHOUT', ('P4A',), tw)): print('=====', tag[1:]); RD.read(rd, [v], hs, dr, tag); R[tag] = json.load(open(f'{D}/READ_{v}{tag}.json'))
    al, wo, b = half_word(R['_ALL'], 'P4A'), half_word(R['_P4A_WITHOUT'], 'P4A'), half_word(R['_ALL'], 'P4B'); a = p4a(al, wo); f = final(a, b)
    json.dump(dict(painter=v, P4A_all=al, P4A_without_touched=wo, P4A=a, P4B=b, FINAL=f, code=md5f(os.path.abspath(__file__)), allowed=md5f(f'{HERE}/FINAL_ALLOWED.txt')), open(fo, 'x'), indent=1); print('P4A, all odd places:', al, '| without the touched windows:', wo, '| P4A:', a, '| P4B:', b); print('FINAL WORD', v + ':', f, fo, md5f(fo))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); main(*sys.argv[1:3])
