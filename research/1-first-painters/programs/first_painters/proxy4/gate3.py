"""
start(DIR): nothing of A3 paints, trains, scores or is read unless DIR (the kit) holds five files that agree with each other:
  
  A3_START.json    written by start3.py fill: md5s of both models, verdict file, family file, split and item files, recipe; the judge's test rules
  RECIPE_A3.md     everything that defines the test, with the md5 of every code file (the judge the test rules: frozen before A3's first read). The code that runs must be the code it lists
  VERDICT.txt      output of the painter's own filed checks reader (cgen v5: read_v5.py 61701ff4); checks A, B, C and D must all be PASS (the lead; the judge the test rulesb). Only the two models it names may paint
  FAMILY3.json     the painted family = THE SETTING for a new painter: name, painter (version, first line of its verdict file, md5 of its settings, training steps), outline source, its own tags
only_fake() / only_real(): --dry, speed and self tests accept made-up windows only (sample FAKE, made by fake3.py); real runs accept none."""
import os, re, sys, json, shutil
import a3data as A
FOLDS = 'LABS/first_painters/data/cgen4/pack_v1/FOLDS.json'                   # px.py reads this one small file (overlap groups of an older pack) at import, from the Mac's path
if A.KIT:
    if not os.path.exists(FOLDS): os.makedirs(os.path.dirname(FOLDS), exist_ok=True); shutil.copyfile(f'{A.CODE}/FOLDS.json', FOLDS)
    assert A.md5f(FOLDS) == A.md5f(f'{A.CODE}/FOLDS.json')
FILES = ('GO_A3.json', 'A3_START.json', 'VERDICT.txt', 'FAMILY3.json', 'RECIPE_A3.md')
CHECKS = dict(A='painted blank papyrus', B='ink painted in place', C='ink painted at a new spot', D='memorisation'); MOCK = 'MOCK, NOT A RESULT | '
TAGS = ('development screen, never credit',); SR = 'replacing half of the real batch with synthetic ink, at equal steps'
def gate(path, painter, dry=False):
    """the verdict file -> dict(md5, lines = the four verdict lines, ckpt = {fold: md5 of final_w.pt}); anything but four passes is refused"""
    assert path and os.path.exists(path), 'REFUSED: no verdict file'; L = open(path).read().split('\n'); mock = any(x.startswith('MOCK') for x in L)
    assert dry or not mock, 'REFUSED: the verdict file is a mock'; L = [x[len(MOCK):] if x.startswith(MOCK) else x for x in L]; assert L[0].startswith(painter['verdict_first_line']), 'REFUSED: not an output of the filed checks reader of this painter'
    assert dry or not any('is REFUSED' in x for x in L), 'REFUSED: the checks reader refused a folder'; V = []
    for c, n in CHECKS.items():
        q = [x for x in L if re.match(rf'{c} {re.escape(n)}\s*: ', x)]; assert len(q) == 1, f'REFUSED: verdict line of check {c} missing or doubled'; assert re.match(rf'{c} {re.escape(n)}\s*: PASS \| \d+ bars: \d+ met, 0 missed, 0 with', q[0]), f'REFUSED: check {c} is not a PASS: {q[0]}'; V.append(q[0])
    K = {int(m[1]): m[2] for m in (re.match(r'model (\d): trained on fold \1, .*\| final_w\.pt ([0-9a-f]{32})$', x) for x in L) if m}; assert set(K) == {0, 1}, 'REFUSED: model md5s missing in the verdict file'
    return dict(md5=A.md5f(path), lines=V, ckpt=K)
def family(path):
    """the family file. outlines = null: the teacher's own letter outlines (v5-plain); else one bank file per cell (format: items3.py), with the id of the the test rulesd gate it passed"""
    F = json.load(open(path)); q = F['painter']; assert all(q.get(k) for k in ('version', 'verdict_first_line', 'cfg_md5', 'steps')) and len(q['verdict_first_line']) > 60, 'REFUSED: the painter is not filled in in the family file'; assert any(re.search(r"A3's ground includes B2 \(split B\) windows: .+ ink painted and scored there$", t) for t in F['tags']), 'REFUSED: the B2 tag of the judge the test rules is missing'; assert F['name'] and F['tags'] and all(isinstance(t, str) for t in F['tags']), 'REFUSED: family without name or tags'
    if F['outlines'] is not None: assert set(F['outlines']) == set(A.CELLS) and all(q['file'] and q['md5'] for q in F['outlines'].values()) and F['outline_gate'], f"REFUSED: family {F['name']}: its outline banks or their gate result are not filled in"
    return F
def recipe(path):
    """"""
    R = re.findall(r'^\| code/(\S+) \| ([0-9a-f]{32}) \|$', open(path).read(), re.M); assert len(R) >= 10, 'REFUSED: no code list in the recipe'; n = 0
    for f, m in R:
        p = f'{A.CODE}/{f}'
        if A.KIT and not os.path.exists(p): continue
        assert os.path.exists(p) and A.md5f(p) == m, f'REFUSED: {f} is not the file frozen in the recipe'; n += 1
    assert {f'proxy4/{f}' for f in CORE} <= {f for f, _ in R} and n >= len(CORE), 'REFUSED: the recipe does not list all code'; return A.md5f(path)
CORE = ('a3data.py', 'gate3.py', 'items3.py', 'paint3.py', 'train3.py')
def start(d, dry=False, step=None):
    """-> the facts every record carries; refuses when one of the five files is missing or does not fit the others"""
    p = {n: f'{d}/{n}' for n in FILES}; assert os.path.exists(p['GO_A3.json']), 'REFUSED: no go file (GO_A3.json, made by hand after the review of the painter)'; gone = [n for n in FILES if not os.path.exists(p[n])]; assert not gone, f'REFUSED: missing in the start folder: {gone}'; g, s = (json.load(open(p[n])) for n in FILES[:2]); m = A.md5f(p['A3_START.json'])
    assert g.get('go') == 'A3' and g.get('by') and g.get('at'), 'REFUSED: the go file says no go'; assert g.get('start_md5') == m, 'REFUSED: the go file is for another A3_START.json'; assert step is None or step in g['steps'], f'REFUSED: the go file does not cover step {step}'
    assert dry or not s['mock'], 'REFUSED: a made-up start file'; assert all(s[k] for k in ('final_w_md5', 'verdict_md5', 'ext_filed', 'family', 'ground', 'recipe_md5')), 'REFUSED: A3_START.json is not filled in'
    F = family(p['FAMILY3.json']); V = gate(p['VERDICT.txt'], F['painter'], dry); assert V['md5'] == s['verdict_md5'], 'REFUSED: another verdict file than the one in A3_START.json'; assert all(s['final_w_md5'][f'model_{f}'] == V['ckpt'][f] for f in (0, 1)), 'REFUSED: the models are not those of the verdict file'
    assert A.md5f(p['FAMILY3.json']) == s['family']['md5'], 'REFUSED: another family file'; assert A.md5f(p['RECIPE_A3.md']) == s['recipe_md5'], 'REFUSED: another recipe than the one in A3_START.json'; rm = recipe(p['RECIPE_A3.md']); return dict(md5=m, recipe=rm, ckpt=V['ckpt'], lines=V['lines'], family=F['name'], tags=[*TAGS, *F['tags']], painter=F['painter'], filed=s['ext_filed'], split_md5=s['ground']['split_md5'], items=s['ground']['items'], go=f"{g['by']}, {g['at']}")
def samples(d): return {q['sample'] for q in json.load(open(f'{d}/MANIFEST_V5.json'))['windows']}
def only_fake(d): assert samples(d) == {'FAKE'}, 'REFUSED: smoke and speed tests run on made-up windows only'
def only_real(d, split, G):
    s = samples(d); assert s <= {'PHerc0139', 'PHerc0814', 'PHerc0500P2'}, f'REFUSED: not public TRAIN scrolls: {s}'; assert A.md5f(split) == G['split_md5'], 'REFUSED: not the split named in A3_START.json'
    q = json.load(open(split)); w = {x['win'] for x in json.load(open(f'{d}/MANIFEST_V5.json'))['windows']}; assert w <= set(q['comp']) and not w & set(q['excluded']), 'REFUSED: a window outside the split, or an excluded one'
def crop_place(p):
    """"""
    assert sys.platform != 'darwin' or os.path.realpath(p).startswith('DISK/prizes_renders/the painter lab/'), 'REFUSED: painted crops may not go to the Mac\'s own disk'
