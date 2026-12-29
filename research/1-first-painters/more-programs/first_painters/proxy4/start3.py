"""The last steps before O71. Launches nothing; each takes about a minute.
1. start3.py fill GROUND FAMILY FINAL_W_MODEL0.pt FINAL_W_MODEL1.pt VERDICT.txt EXT_FILED_ID RECIPE_A3.md      GROUND = folder name in data/proxy4/grounds, FAMILY = file name in data/proxy4/families (v5-plain, v5-warp)
   writes data/proxy4/start_<md5>/A3_START.json = the ONE place that holds the md5s of the painter's two final_w.pt, of the verdict file, the family, the split, the items and the recipe. Refuses unless the painter's checks A-D all PASS and the two files are the models the verdict file names.

3. start3.py build START_FOLDER STEP FINAL_W_MODEL0.pt FINAL_W_MODEL1.pt        refuses without the go file; builds both kits and the 4 specs of that step inside START_FOLDER
   a retry that keeps finished records: start3.py retry START_FOLDER STEP FINAL_W_MODEL0.pt FINAL_W_MODEL1.pt RUNS_DIR CELL"""
import sys, os, json, shutil
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import gate3 as G, a3data as A
P4 = os.environ.get('A3_P4') or f'{A.S}/data/proxy4'; FETCH = f'{A.S}/data/cgen5/FETCH5_LIST.json'                                    # A3_P4: another root, for tests
def fill(ground, fam, ck0, ck1, vf, ext, rf, root=P4, mock=False):
    GD = f'{root}/grounds/{ground}'; ff = f'{root}/families/{fam}.json'; F = G.family(ff); V = G.gate(vf, F['painter'], mock); assert ext.startswith('the judge'), 'the id of the judge\'s test rules, e.g. the judge-22'; m = {f'model_{f}': A.md5f(p) for f, p in enumerate((ck0, ck1))}; assert all(m[f'model_{f}'] == V['ckpt'][f] for f in (0, 1)), 'REFUSED: a final_w.pt is not the model named in the verdict file'
    sp = A.md5f(f'{GD}/SPLIT3.json'); S = json.load(open(f'{GD}/SPLIT3.json')); O = json.load(open(f'{GD}/OVERLAP3.json')); I = json.load(open(f"{GD}/{F['name']}/ITEMS3.json")); assert O['split_md5'] == sp and O['largest'] < .01, 'REFUSED: overlap assert missing or for another split'; assert I['split_md5'] == sp and I['family'] == F['name'] and I['family_md5'] == A.md5f(ff) and set(I['files']) == set(A.CELLS), 'REFUSED: items of another split or family'
    t = open(rf).read(); rm = G.recipe(rf); assert all(x in t for x in [sp, A.md5f(ff), A.md5f(f'{GD}/OVERLAP3.json'), *I['files'].values()]), 'REFUSED: the recipe names another split, family or item list'
    s = dict(mock=mock, recipe_md5=rm, final_w_md5=m, final_w_mb=[round(os.path.getsize(p) / 1e6, 1) for p in (ck0, ck1)], verdict_md5=V['md5'], ext_filed=ext, family=dict(name=F['name'], md5=A.md5f(ff)), ground=dict(name=ground, split_md5=sp, overlap_md5=A.md5f(f'{GD}/OVERLAP3.json'), largest_overlap=O['largest'], exclude=S['exclude'], items=I['files'])); t = json.dumps(s, indent=1); import hashlib; h = hashlib.md5(t.encode()).hexdigest(); D = f'{root}/start_{h[:8]}'; os.makedirs(D, exist_ok=True)
    open(f'{D}/A3_START.json', 'w').write(t); shutil.copyfile(vf, f'{D}/VERDICT.txt'); shutil.copyfile(ff, f'{D}/FAMILY3.json'); shutil.copyfile(rf, f'{D}/RECIPE_A3.md'); print(t); print(f'\n{D}/A3_START.json {h}\nAfter the go, type this by hand into {D}/GO_A3.json and put "A3" for the first null:'); print(json.dumps(dict(go=None, by=None, at=None, steps=[1], start_md5=h))); return D
def build(D, step, ck0, ck1, root=P4, done=None, fetch=FETCH, dry=False):
    import kit3
    G.start(D, dry, step); g = json.load(open(f'{D}/A3_START.json'))['ground']['name']
    for f in (0, 1):
        if not done or int(done[1][0]) == f: kit3.build(f, (ck1, ck0)[f], D, f'{root}/grounds/{g}', fetch, f'{D}/kit_s{step}_f{f}' + (f'_retry_{done[1]}' if done else ''), f'{D}/specs', step, dry, done=done)
if __name__ == '__main__':
    a = sys.argv[1:]; assert a and a[0] in ('fill', 'build', 'retry') and len(a) == dict(fill=8, build=5, retry=7)[a[0]], __doc__
    fill(*a[1:]) if a[0] == 'fill' else build(a[1], int(a[2]), a[3], a[4], done=(a[5], a[6]) if a[0] == 'retry' else None)
