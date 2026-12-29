""""""
import sys, os, importlib.util
H = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['p4_ctfetch.py', '--touched']
sp = importlib.util.spec_from_file_location('cf_', f'{H}/p4_ctfetch.py'); F = importlib.util.module_from_spec(sp); sp.loader.exec_module(F)
left = F.need(); segs = sorted({l.split()[0] for l in open('LABS/places/paris4_segs.tsv') if l.strip()})
print(' '.join(s for s in segs if not any(k[0] == s for k in left)))
