# exact obs crops (obs.py placement part, argus3 stubbed, no observers) + obs.py's own cue_row -> raw per-crop cue values
import sys,json; OUT=sys.argv[1]; C='LABS/first_painters/code/'; OBS=C+'obs.py'; sys.path.insert(0,C); sys.argv=[OBS]+sys.argv[2:]
s=open(OBS).read(); a="def a3_add(d, vol):\n"; assert s.count(a)==1; s1=s[:s.index('# ---------------- fit / score ----------------')].replace(a,a+"    d['_a3'] = 0; return\n")
G=dict(__name__='__main__',__file__=OBS); exec(compile(s1,OBS,'exec'),G)
c0=s.index('RB = np.array([1 / 16'); c1=s.index('CUES = dict(bp_noise_ratio'); exec(compile(s[c0:c1],OBS,'exec'),G)
json.dump(dict(md5=G['CROP_MD5'],rows=[dict(kind=d['kind'],st=d['st'],seg=d['seg'],fold=d['fold'],uid=d['uid'],ci=int(d['ci']),cue=[float(v) for v in G['cue_row'](d['x'],d['_mask'])]) for d in G['data']]),open(OUT,'w'))
