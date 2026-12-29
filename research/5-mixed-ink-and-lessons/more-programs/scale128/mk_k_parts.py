"""
  parts OUT                 -> OUT/LIST_1.json .. LIST_3.json: bucket, root, pieces, masks, windows as piece + block. Number n of part k is place 867 (k - 1) + n of the filed order
  home FETCHED DIR ..       DIR = what came home of part 1, 2, 3 (sums.json): against REAL64's own record of the same windows (FETCHED_P4.json): kept and left out alike, md5 of scan and map, shares of ink and papyrus"""
import sys, json, hashlib, os; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); CUT = (0, 867, 1734, 2600); HOST = 'vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'; ROOT = 'PHercParis4/segments/'
def parts(o):
    md5(f'{o}/LIST_K.json') == '5b3c58e7b8a4f914c927d0cc8273b6ff' and md5(f'{o}/MASKS_K.npz') == 'c8de1c024c92ea8947082dc5d21057a2' or sys.exit('another list'); L = json.load(open(f'{o}/LIST_K.json')); W = L['windows']; len(W) == CUT[-1] and [w['rank'] for w in W] == list(range(len(W))) and L['faint'] is False or sys.exit('order'); n = []
    P = [{k: p.get(k) for k in ('seg', 'sv', 'new', 'sec', 'canvas', 'level2')} for p in L['pieces']]; all(q is None or q.startswith(ROOT) for p in P for q in (p['sv'], p['new'], p['sec'])) or sys.exit('root')
    for i in range(3):
        f = f'{o}/LIST_{i + 1}.json'; os.path.exists(f) and sys.exit('there already'); json.dump(dict(host=HOST, root=ROOT, masks=dict(file='MASKS_K.npz', md5=L['masks']['md5']), pieces=P, windows=[{k: w[k] for k in ('p', 'by', 'bx')} for w in W[CUT[i]:CUT[i + 1]]]), open(f, 'w')); r = json.load(open(f))['windows']; n += r; print(f'LIST_{i + 1}.json', md5(f), len(r), 'windows', f'{len(r) * 17 * 2 ** 20 / 1e9:.1f} GB of scans')
    print('together the filed list, in order:', n == [{k: w[k] for k in ('p', 'by', 'bx')} for w in W])
def home(f, *dirs):
    R = {r['rank']: r for r in json.load(open(f))['windows']}; same = dict(scan=0, map=0); other, far, n, kept = [], [], 0, 0
    for k, d in enumerate(dirs):
        for i, v in json.load(open(f'{d}/sums.json'))['windows'].items():
            r = R[CUT[k] + int(i)]; n += 1; a, b = isinstance(v, str), bool(r['why'])
            if a != b: other.append((r['rank'], v if a else 'kept', r['why'] or 'kept')); continue
            if a: continue
            kept += 1; same['scan'] += v[0] == r['md5_sv17']; same['map'] += v[1] == r['md5_t']; (abs(v[3] - r['ink']) > .002 or abs(v[4] - r['papyrus']) > .002) and far.append(r['rank'])
    print(f'{n} windows compared, {kept} kept by both; the same bytes: scans {same["scan"]}, maps {same["map"]}; kept by one side only {len(other)} {other[:5]}; shares of ink or papyrus more than .002 apart: {len(far)} {far[:5]}'); sys.exit(0 if not other and not far else 1)
if __name__ == '__main__': dict(parts=parts, home=home)[sys.argv[1]](*sys.argv[2:])
