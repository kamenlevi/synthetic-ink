"""results_json.py COUNT.log SEEN.log OUT.json : the numbers of the one count and of the look SEEN, as printed, into the page's figure file. No rounding, no choice."""
import re,sys,json; c,s=open(sys.argv[1]).read(),open(sys.argv[2]).read(); n=r'(-?\d*\.\d+)'
def line(k):
    m=re.search(rf'^{k}\s+{n} \[{n}, {n}\] \| starts((?: {n})+)',c,re.M); return dict(score=float(m[1]),low=float(m[2]),high=float(m[3]),starts=[float(v) for v in m[4].split()])
def look(k): m=re.search(rf'{re.escape(k)}:? ?(?:P )?{n} \[{n}, {n}\]',s); return dict(score=float(m[1]),low=float(m[2]),high=float(m[3]))
o=dict(seen_note='The reader that won the First Letters prize; it never learned from painted ink. Bars: 95 % ranges',seen=[dict(name='real ink',kind='real',**look('H, real ink at home')),dict(name='painted ink, ordinary strength',kind='painted',**look('DIAL 1, THE HONEST ONE')),dict(name='painted ink, strength by lot (0.7 to 3.5)',kind='painted',**look('THE FIXED SPREAD (.7 to 3.5)'))],
 teaches_note='Small readers taught from nothing, judged on real ink they never saw. Bars: 97.5 % ranges; lines: single starts',teaches=[dict(name=a,kind=k,**line(t)) for t,a,k in (('T90','90 real strokes','real'),('TP','painted ink alone','painted'),('TB','90 real strokes + painted ink','painted'),('TN','90 real strokes + the same papyrus, unpainted','bare'),('T887','all 887 real strokes','real'))])
json.dump(o,open(sys.argv[3],'w'),indent=1); print(json.dumps(o)[:300])
