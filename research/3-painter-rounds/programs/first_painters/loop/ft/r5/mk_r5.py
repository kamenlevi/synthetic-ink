"""loop/ft/r5/mk_r5.py: round 5's three cloud files out of the calibration kit's, by named replacements only:

first45.py = cloud/first4.py with ft3.py
pod_ft5.py = cloud/pod_ft.py: runs first45.py; a painter's short name (without its paths) names logs and results
mkkit5.py  = cloud/mkkit.py: ft3.py is the trainer; round 5's files, start 514 and the three files above go into a zip of their own (r5.zip) beside the frozen small.zip and ink.zip; the check batches come from the trace itself; script0211/code/gen.py may go (letters drawn from strokes, no scan and no outline in it)"""
import hashlib, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); md5 = lambda b: hashlib.md5(b).hexdigest(); FT2, FT3 = md5(open('ft2.py', 'rb').read()), md5(open('ft3.py', 'rb').read())
def make(src, dst, *rep):
    t = open(src).read()
    for a, b, n in rep: assert t.count(a) == n, (src, a[:70], t.count(a)); t = t.replace(a, b)
    open(dst, 'w').write(t); print(dst, md5(t.encode()), 'from', src, md5(open(src, 'rb').read()))
make('cloud/trace.py', 'r5/trace5.py', ('import ft2 as T', 'import ft3 as T', 1), ('T.logs_of(T.STREAMS[st][1], seed)', "None if st.startswith('NEW=') else T.logs_of(T.STREAMS[st][1], seed)", 1), ('loop/ft/cloud/trace.py', 'loop/ft/r5/trace5.py (made by mk_r5.py from cloud/trace.py)', 1), ("Exactly as ft2.py's", "exactly as ft3.py's", 0), ("Builds the stream exactly as ft2.py's", "Builds the stream exactly as ft3.py's", 1))
make('cloud/first4.py', 'r5/first45.py', ('ft2 as T', 'ft3 as T', 1), ('loop/ft/cloud/first4.py', 'loop/ft/r5/first45.py (made by mk_r5.py from cloud/first4.py)', 1))
make('cloud/pod_ft.py', 'r5/pod_ft5.py', ("'cloud/first4.py'", "'r5/first45.py'", 1), ("name = lambda l: f'{l[0]}_p{l[1]}_b{l[2]}'", "name = lambda l: f\"{l[0][4:].split(':')[0] if l[0].startswith('NEW=') else l[0]}_p{l[1]}_b{l[2]}\"", 1), ('ft2.py', 'ft3.py', open('cloud/pod_ft.py').read().count('ft2.py')))
make('cloud/mkkit.py', 'r5/mkkit5.py',
     (f"FT2 = '{FT2}'", f"FT2, FT3 = '{FT2}', '{FT3}'", 1),
     ("'LABS/READERWORK/ds/unitscore.py')", "'LABS/READERWORK/ds/unitscore.py', 'script0211/code/gen.py')", 1),
     ("def main(out, lists, static, *traces):", "def main(out, lists, static, extra, *traces):", 1),
     ("files = S['files']; T = {}", "files = S['files']; R5 = json.load(open(extra))['files']; set(R5) & set(files) and stop('a file in both lists'); base = list(files); files.update(R5); T = {}", 1),
     ("j['ft2'] == FT2 or stop(f'{t}: another ft2.py')", "j['ft2'] == FT3 or stop(f'{t}: another ft3.py')", 1),
     ("p.endswith('/cloud/trace.py')", "p.endswith('/r5/trace5.py') or (p == f'{FT}/ft3.py' and q['md5'] == FT3)", 1),
     ("miss = {s[0] for q in L.values() for s in q} - set(T);", "miss = {s for s in {s[0] for q in L.values() for s in q} - set(T) if not covered(s, T, files)};", 1),
     ("def main(out,", """def covered(s, T, files):
    \"\"\"a painter row that wasn't traced itself: allowed if a row of the same dv.py and the same side was, and if its dials file and EVERY file its dials name are in the list with the md5 the dials give\"\"\"
    if not s.startswith('NEW='): return False
    d, f = s.split(':')[1:]; h = json.load(open(f))['side']; near = [t for t in T if t.startswith('NEW=') and t.split(':')[1] == d and json.load(open(t.split(':')[2]))['side'] == h]; bad = [f] if f not in files or files[f]['md5'] != md5(f) else []
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, str) and v.startswith('/'): m = o.get(k + '_md5') or (o.get('md5') if k == 'path' else None); (v in files and files[v]['md5'] == m) or bad.append(v)
                else: walk(v)
        elif isinstance(o, list): [walk(v) for v in o]
    walk(json.load(open(f))['dials']); return bool(near) and f'{d}/dv.py' in files and not bad
def main(out,""", 1),
     ("FTF = f'{FT}/ft2.py'; md5(FTF) == FT2 or stop('ft2.py')", "FTF = f'{FT}/ft3.py'; md5(FTF) == FT3 or stop('ft3.py')", 1), ("files[FTF] = dict(md5=FT2,", "files[FTF] = dict(md5=FT3,", 1), ("ft_md5=FT2,", "ft_md5=FT3,", 1),
     ("F4 = f'{FT}/cloud/first4.py'", "F4 = f'{FT}/r5/first45.py'", 1),
     ("for c in chk.values(): j = json.load(open(f'{FT}/cloud/first4_{c[0]}_{c[2]}.json')); j['md5'] == T[c[0]]['first4'] or c[2] != T[c[0]]['seed'] or stop('the check batches differ from the trace'); first4[f\"{j['stream']} {j['seed']}\"] = j", "for c in chk.values(): T[c[0]]['seed'] == c[2] or stop('the check stream was traced at another seed'); first4[f'{c[0]} {c[2]}'] = T[c[0]]['first4_full']", 1),
     ("small = [p for p in files if p not in big and p not in ink]", "OLD2 = [f'{FT}/ft2.py', f'{FT}/cloud/first4.py']; [files.setdefault(p, dict(md5=md5(p), bytes=os.path.getsize(p))) for p in OLD2]; small = [p for p in base if p not in big and p not in ink and p not in OLD2] + OLD2; r5 = [p for p in files if p not in big and p not in ink and p not in small]", 1),
     ("(('small.zip', small), ('ink.zip', ink)):", "(('small.zip', small), ('ink.zip', ink), ('r5.zip', r5)):", 1),
     ("        elif z == 'small.zip':\n", "        elif z != 'ink.zip':\n", 1), ("zips=['small.zip', 'ink.zip']", "zips=['small.zip', 'ink.zip', 'r5.zip']", 1),
     ("runner=md5(f'{FT}/cloud/pod_ft.py')", "runner=md5(f'{FT}/r5/pod_ft5.py')", 1),
     ('"""loop/ft/cloud/mkkit.py OUTDIR LISTS.tsv static.json TRACE.json [...]', '"""loop/ft/r5/mkkit5.py OUTDIR LISTS5.tsv static.json static5.json TRACE.json [...] (made by mk_r5.py from cloud/mkkit.py)', 1))
