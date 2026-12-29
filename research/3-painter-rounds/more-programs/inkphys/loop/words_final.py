"""lab inkphys loop/words_final.py: the round's words after the judge's guards (the judge 11:00:55, 11:26:53, 11:32:31, 11:33:27). Runs right after 'round.py read'. ONLY THESE WORDS ARE QUOTED; round.py's word lines are 'before the guards'.
It can turn a word into CANNOT TELL (cells, TARGET) or into NOT SHOWN (BETTER). It never adds one: TARGET is recomputed from the guarded cells by the filed rule (REACHED = all 8 cells REACHED; NOT REACHED = any cell NOT REACHED; else CANNOT TELL).
Cells: (a) real-against-real mean of 12 repeats below .485: no REACHED there; above .515: no NOT REACHED there (RRCHECK.json for the CNN, FEATGUARD.json for the features; both must equal round.py's own means). (b) CNN mask control: any cell ABOVE: no absolute word from the CNN; a cell BELOW: no REACHED there. (c) feature mask control not CLOSED: no absolute word from the features.
BETTER needs three shares within 5 points between the versions, on each half: letters with 'other ink' within 20 px (maskctl.py shares), borrowed masks cut off at the letter (cutoff.py: real side, painted side and their gap), painted letters with unmasked painted neighbour ink within 20 px (nbcount.py, over the letters the round scores).
"""
import sys, os, subprocess; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
FAULT = "may come partly from a fault in our crops (unmasked painted neighbours)"; CT = 'CANNOT TELL'; CELLS = [f'{h} {f} {fr}' for h in ('P4A', 'P4B') for f in ('gbm', 'cnn') for fr in ('crop', 'window')]
def guard(word, cell, mean, cnnmask, featmask):
    """-> (word, reasons)"""
    fam = cell.split()[1]; why = []
    if word == 'REACHED' and mean < .485: why.append(f'real-against-real mean {mean:.3f} < .485')
    if word == 'NOT REACHED' and mean > .515: why.append(f'real-against-real mean {mean:.3f} > .515')
    if fam == 'cnn' and 'ABOVE' in cnnmask.values(): why.append('CNN mask control ABOVE')
    if fam == 'cnn' and word == 'REACHED' and cnnmask[cell] == 'BELOW': why.append('CNN mask control BELOW in this cell')
    if fam == 'gbm' and featmask != 'CLOSED': why.append('feature mask control not closed')
    return (CT if why and word in ('REACHED', 'NOT REACHED') else word), why
def target(w): return 'REACHED' if len(w) == 8 and set(w.values()) == {'REACHED'} else 'NOT REACHED' if 'NOT REACHED' in w.values() else CT
def better(raw, shares):
    bad = [k for k, d in shares.items() if d > 5]; return ('NOT SHOWN' if raw == 'BETTER' and bad else raw), bad
def lines(script, *a):          # the checked count scripts themselves, their own words
    p = subprocess.run([sys.executable, '-I', '-B', f'{HERE}/{script}', *a], capture_output=True, text=True); p.returncode == 0 or stop(script + ' failed'); q = [x for x in p.stdout.splitlines() if 'WITHIN 5' in x or 'MORE THAN 5' in x]; len(q) == 2 and {x[:3] for x in q} == {'P4A', 'P4B'} or stop(script + ': two lines expected'); return {f'{script} {x[:3]}': (0. if 'WITHIN 5' in x else 99.) for x in q}, p.stdout.splitlines()
def neighbours(rd, off, on):
    s, sh = {}, {}
    for h in ('P4A', 'P4B'):
        for v in (off, on):
            J = json.load(open(f'{HERE}/nb/NB_{rd}_{v}_{h}.json')); J['paint'] == md5f(f'{HERE}/{rd}/PAINT_{v}_{h}.npz') or stop('count of other crops'); J['aligned'] >= .99 or stop('letters not aligned'); hit = {(r['k'], r['pair'], r['view']): r['unmasked20'] > 0 for r in J['rows']}
            t = next(t for t in json.load(open(f'{HERE}/{rd}/TASKS_{h}_{v}.json'))['tasks'] if t['id'] == f'{v}|crop|0'); z = np.load(t['B']); s[v, h] = float(np.mean([hit[int(z['k'][i]), int(z['pair'][i]), str(z['view'][i])] for i in t['ib']]))
        sh[f'nbcount.py {h}'] = 100 * abs(s[on, h] - s[off, h]); print(f'{h} scored painted letters with unmasked painted neighbour ink within 20 px: {off} {s[off, h]:.3f}, {on} {s[on, h]:.3f}:', 'WITHIN 5' if sh[f'nbcount.py {h}'] <= 5 else 'MORE THAN 5')
    return sh, {f'{v} {h}': round(x, 4) for (v, h), x in s.items()}
def main(rd, vs):
    D = f'{HERE}/{rd}'; off, on = vs; fo = f'{D}/WORDS_FINAL.json'; os.path.exists(fo) and stop('exists: once'); F = dict(read=f'{D}/READ_{off}_{on}.json', rr=f'{D}/RRCHECK.json', feat=f'{D}/FEATGUARD.json', cnnmask=f'{HERE}/maskctl/READ_cnn.json', featmask=f'{HERE}/maskctl/READ_painted.json'); J = {k: json.load(open(f)) for k, f in F.items()}
    'cells' in J['read'] and J['read']['cells'] or stop('round.py gave no word: nothing to guard'); J['rr']['PASS'] is True or stop('RRCHECK did not pass'); J['rr']['round'] == J['feat']['round'] == rd or stop('guards of another round')
    M = {k: c['mean12'] for q in ('rr', 'feat') for k, c in J[q]['cells'].items()}; set(M) == set(CELLS) and all(abs(M[k] - J['read']['controls'][k]['real_vs_real']['mean']) < 2e-4 for k in CELLS) or stop('real-against-real means differ from round.py'); cm = {k: c['word'] for k, c in J['cnnmask']['cells'].items()}; set(cm) == {k for k in CELLS if ' cnn ' in k} or stop('CNN mask cells')
    out = dict(round=rd, code=md5f(os.path.abspath(__file__)), inputs={k: md5f(f) for k, f in F.items()}, cells={}, TARGET={})
    for v in vs:
        w = {}
        for k in CELLS:
            c = J['read']['cells'].get(f'{v} | {k}')
            if c is None: continue          # a failed device check: no CNN word
            w[k], why = guard(c['word'], k, M[k], cm, J['featmask']['WORD']); w[k] in (c['word'], CT) or stop('a word was added'); out['cells'][f'{v} | {k}'] = dict(before=c['word'], word=w[k], why=why); print(f'{v:8s} {k:16s} {w[k]}' + (f'   (before the guards: {c["word"]}; {"; ".join(why)})' if w[k] != c['word'] else ''))
        t = target(w); b = J['read'][f'TARGET {v}']; t in (b, CT) or stop('a TARGET word was added'); out['TARGET'][v] = dict(before=b, word=t) | (dict(must_say=FAULT) if t == 'NOT REACHED' else {}); print('TARGET', v, t + (f'; {FAULT}' if t == 'NOT REACHED' else ''), f'(before the guards: {b})')
    a, la = lines('maskctl.py', 'shares', rd, f'{off},{on}'); b, lb = lines('cutoff.py', rd, f'{off},{on}'); n, ns = neighbours(rd, off, on); sh = a | b | n; [print(' ', x) for x in la + lb if 'WITHIN' in x or 'MORE' in x]; raw = J['read']['WORD']; w, bad = better(raw, sh); out['ON_OFF'] = dict(before=raw, word=w, more_than_5_points=bad, neighbour_shares=ns, printed=la + lb); print(f'WORD {on} against {off}: {w} (before the guards: {raw})', 'shares more than 5 points apart: ' + ', '.join(bad) if bad else 'all shares within 5 points')
    json.dump(out, open(fo, 'x'), indent=1); print(fo, md5f(fo))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); main(sys.argv[1], sys.argv[2].split(','))
