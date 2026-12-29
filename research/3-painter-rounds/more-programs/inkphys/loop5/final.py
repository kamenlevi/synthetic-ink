"""
P4A decides on ALL its odd places; the same scores are read again without the 55 windows of TOUCHED_ODD_P4A.tsv. If that read gives the opposite definite word, P4A reads 'CONTRADICTED: not decided' and goes back to the judge; CANNOT TELL is no contradiction. P4B decides on all its odd places.
FINAL REACHED = REACHED on both halves; NOT REACHED = on either half; else CANNOT TELL. Controls and guards are those of round.py read, run on these letters.

       final.py read ROUND VERSION        -> ROUND/FINAL.json, once"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *; import round as RD, re, glob
TOUCHED = f'{LB}/inkphys/loop/TOUCHED_ODD_P4A.tsv'; ROUND, PAINTER, KS = 'final1', 'v4ro1', (410000, 411200)
def half_word(J, h):
    """the filed rule on one half's cells; None = a control failed"""
    q = [c['word'] for k, c in J['cells'].items() if k.split(' | ')[1].split()[0] == h and 'word' in c]; return None if J.get('WORD') == 'NO WORD (control)' else 'NOT REACHED' if 'NOT REACHED' in q else 'REACHED' if len(q) == 4 and set(q) == {'REACHED'} else 'CANNOT TELL'
def p4a(al, wo): return 'NO WORD (control)' if al is None else 'CONTRADICTED: not decided' if {al, wo} == {'REACHED', 'NOT REACHED'} else al
def final(a, b): return 'NO WORD (control)' if 'NO WORD (control)' in (a, b) or b is None else 'NOT DECIDED (P4A contradicted)' if a.startswith('CONTRA') else 'NOT REACHED' if 'NOT REACHED' in (a, b) else 'REACHED' if a == b == 'REACHED' else 'CANNOT TELL'
def filed():
    """every file listed in the test page is on disk as filed; the judge's yes names this very rule"""
    t = open(f'{HERE}/FILED_LOOP.md').read(); L = re.findall(r'^- (\S+) ([0-9a-f]{32})$', t, re.M); len(L) == 23 or stop(f'{len(L)} files in the rule, 23 expected'); bad = [f for f, m in L if md5f(f if f[0] == '/' else f'{HERE}/{f}') != m]; bad and stop('not the filed file: ' + ', '.join(bad)); m8 = md5f(f'{HERE}/FILED_LOOP.md')[:8]
    os.path.exists(f'{HERE}/FILED_YES.txt') and any('[the judge]' in l and m8 in l for l in open(f'{HERE}/FILED_YES.txt').read().splitlines()) or stop("the test page.txt lacks the judge's line naming this rule"); return dict(L)
def allowed(rd, v):
    allow_final('FINAL'); (rd, v) == (ROUND, PAINTER) or stop('not the filed round and painter'); any('[the judge]' in l and 'ODD PLACES MAY BE OPENED' in l and v in l and 'FINAL WORD' in l.upper() for l in open(f'{HERE}/FINAL_ALLOWED.txt').read().splitlines()) or stop("FINAL_ALLOWED.txt lacks the judge's line for the final word with this painter")
def scored_by(D, vs, halves=('P4A', 'P4B')):
    """every score file comes from the code, start weights and device now on disk (= the filed ones, see filed())"""
    os.environ.get('CNN_PRE') and stop('CNN_PRE is set'); cnn = dict(code=md5f(f'{HERE}/fitcnn.py'), cnn3=md5f(f'{HERE}/cnn3.py'), pre=md5f(f'{HERE}/PRE.pt')); n = 0
    for h in halves:
        for v in vs:
            json.load(open(f'{D}/TASKS_{h}_{v}.json'))['code'] == md5f(f'{HERE}/round.py') or stop(f'{h} {v}: task file made by another round.py')
            for pat, want in ((f'P_gbm_{h}_{v}_?.npz', dict(code=md5f(f'{HERE}/fit.py'))), (f'P_cnn_{h}_{v}_0.npz', cnn | dict(dev='mps')), (f'D_rep_{h}_{v}.npz', cnn | dict(dev='mps')), (f'D_cpu_{h}_{v}_?.npz', cnn | dict(dev='cpu')), (f'D_res_{h}_{v}.npz', cnn | dict(dev='cpu'))):
                for f in glob.glob(f'{D}/{pat}'): z = np.load(f); n += 1; all(str(z[k]) == w for k, w in want.items()) or stop(f'{f}: other code or device')
            for f in glob.glob(f'{D}/X_{h}_*.npz'): n += 1; str(np.load(f)['code']) == md5f(f'{HERE}/bal.py') or stop(f'{f}: other bal.py')
    return n
def pre(rd, v, k0, k1):
    allowed(rd, v); (int(k0), int(k1)) == KS or stop('not the filed draws'); L = filed(); R = json.load(open(f'{HERE}/mock6/REHEARSAL.json')); R['WORD'] == 'PASS' or stop('the rehearsal did not pass'); bad = [k for k, m in R['code'].items() if md5f(f'{HERE}/{k}') != m]; bad and stop('code changed since the rehearsal: ' + ', '.join(bad)); print('PRE', rd, v, 'PASS:', len(L), 'filed files, rehearsal', md5f(f'{HERE}/mock6/REHEARSAL.json'))
def main(rd, v):
    allowed(rd, v); filed(); D = f'{HERE}/{rd}'; fo = f'{D}/FINAL.json'; os.path.exists(fo) and stop('exists: once'); print(scored_by(D, [v]), 'score and feature files from the filed code')
    T = table(); md5f(TOUCHED).startswith('e6608114') or stop('touched list'); tw = {l.split('\t')[0] for l in open(TOUCHED).read().splitlines()[1:]}; len(tw) == 55 or stop('55 windows expected')
    dropped = {}
    for h in ('P4A', 'P4B'):
        w = np.load(f'{D}/F_REAL_{h}.npz')['win'].tolist(); q = np.load(f'{D}/F_{v}_{h}.npz'); all(T[x][2] == 'FINAL' and T[x][0] == h for x in w + q['win'].tolist()) or stop('letters of other places'); KS[0] <= q['k'].min() and q['k'].max() < KS[1] or stop('other draws')
        print(h, 'real letters at odd places', len(w), 'places', len({T[x][1] for x in w}), '| painted', len(q['k']), f'| real letters in the 55 touched windows {sum(x in tw for x in w)} (filed count: 389)' if h == 'P4A' else '')
        d = [np.load(t['X']) for t in {t['X']: t for t in json.load(open(f'{D}/TASKS_{h}_{v}.json'))['tasks'] if t['id'].startswith(v + '|') and 'gbm' in t['fam']}.values()]; q = [[int((~z[k]).sum()) for z in d] for k in ('keep_a', 'keep_b')]; dropped[h] = dict(real=q[0], painted=q[1]); print(h, 'letters bal.py dropped (no partner mask fits), per feature repeat: real', q[0], 'painted', q[1])
    R = {}
    for tag, hs, dr in (('_ALL', ('P4A', 'P4B'), ()), ('_P4A_WITHOUT', ('P4A',), tw)):
        if tag != '_ALL' and R['_ALL'].get('WORD') == 'NO WORD (control)': print('no second read: a control failed, so no painted number is computed'); continue
        print('=====', tag[1:]); RD.read(rd, [v], hs, dr, tag); R[tag] = json.load(open(f'{D}/READ_{v}{tag}.json'))
    al, wo, b = half_word(R['_ALL'], 'P4A'), half_word(R.get('_P4A_WITHOUT', dict(cells={}, WORD='NO WORD (control)')), 'P4A'), half_word(R['_ALL'], 'P4B'); a = p4a(al, wo); f = final(a, b)
    json.dump(dict(dropped_by_bal=dropped, painter=v, P4A_all=al, P4A_without_touched=wo, P4A=a, P4B=b, FINAL=f, code=md5f(os.path.abspath(__file__)), rule=md5f(f'{HERE}/FILED_LOOP.md'), allowed=md5f(f'{HERE}/FINAL_ALLOWED.txt')), open(fo, 'x'), indent=1); print('P4A, all odd places:', al, '| without the touched windows:', wo, '| P4A:', a, '| P4B:', b); print('letters dropped by bal.py:', dropped); print('FINAL WORD', v + ':', f, fo, md5f(fo))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); {'pre': pre, 'read': main}[sys.argv[1]](*sys.argv[2:])
