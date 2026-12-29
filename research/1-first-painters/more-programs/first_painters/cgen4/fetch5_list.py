""""""
import sys, json, hashlib
S = 'LABS/first_painters/'; FG = 'LABS/TUNERS/data'; P, O = sys.argv[1:3]; M = json.load(open(f'{P}/MANIFEST_V5.json')); W = []
for w in M['windows']:
    j = json.load(open(f"{S}/data/d1merged2/{w['win']}/win.json" if w['src'] == 'D1' else f"{FG}/proxy_win/{w['win']}/win.json")); assert (j['seg'], j['y0'], j['x0'], j['sample']) == (w['seg'], w['y0'], w['x0'], w['sample'])
    W.append(dict(win=w['win'], sample=w['sample'], seg=w['seg'], y0=w['y0'], x0=w['x0'], sv=j['sv'], md5=w['md5_sv17']))
json.dump(dict(what='public TRAIN windows of cgen v5 (MANIFEST_V5 ' + hashlib.md5(open(f'{P}/MANIFEST_V5.json', 'rb').read()).hexdigest() + ')', layers=M['layers'], windows=W), open(O, 'w'), indent=0)
print(len(W), 'windows,', len({w['sv'] for w in W}), 'volumes, list md5', hashlib.md5(open(O, 'rb').read()).hexdigest())
