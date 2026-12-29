"""
  Job folders: each run is p4-pubfm0-S, its zen3 twin p4-pubfm0-Sz (the lead 19:13) or its fixed-code resend p4-pubfm0-Sv2 (the replay -511r / -511rz / -511rv2); exactly one must hold the record.
  band  POD_OUT BAND.json : reads ONLY the 3 original PUBF-M0 records (p4-pubfm0-511 / -512 / -513 or their z / v2 names, never -511r / -511rz / -511rv2) and files
        band = SD (ddof 1) of their final train_loss. Refuses if BAND.json exists. Post its md5 BEFORE running 'class'.
  class POD_OUT BAND.json BAND_MD5 OUT.json : refuses unless BAND.json has the posted md5; only then opens p4-pubfm0-511r.
        PASS           = weights md5 equal (bitwise).
        NONDETERMINISM = every recorded INPUT md5 equal (code, split, hosts, kit, items, c_file), equal VALUES (arm, seed, steps, dry, mode, F_FE3, strict_blank_removed, net), and |loss_511r - loss_511| <= band.
        FAULT          = any recorded input md5 or value differs, or the gap exceeds band -> both paint arms void ((255e) 1).
        
"""
import sys, os, json, hashlib, time, statistics
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
def job(po, base, s):
    """the one job folder of this run: base, its zen3 twin base + 'z' (the lead 19:13) or its fixed-code resend base + 'v2' (pod3d_p4f2, the painter lab 19:2x); refuses unless exactly one holds a record (a seed must not run twice)"""
    J = [j for j in (base, base + 'z', base + 'v2') if os.path.exists(f'{po}/{j}/out/T3__PUBFM0__0B__s{s}.json')]; len(J) == 1 or sys.exit(f'REFUSED: {base}: {len(J)} records (need exactly 1 of {base} / {base}z / {base}v2)'); return J[0]
REC = lambda po, j, s: json.load(open(f'{po}/{j}/out/T3__PUBFM0__0B__s{s}.json'))
INPUTS = ('code', 'split', 'hosts', 'kit', 'items', 'c_file')
VALUES = ('arm', 'seed', 'steps', 'dry', 'mode', 'F_FE3', 'strict_blank_removed', 'net')      # the checker 18:32 (a): equal settings too
def host(po, j):
    h = [l.strip() for l in open(f'{po}/{j}/run.log') if ' host {' in l][:1]; e = json.load(open(f'{po}/{j}/env.json')) if os.path.exists(f'{po}/{j}/env.json') else {}
    return dict(host=h[0] if h else None, image=e.get('image') or e.get('IMAGE') or {k: v for k, v in e.items() if 'image' in k.lower()})
def band(po, out):
    os.path.exists(out) and sys.exit('REFUSED: band file exists')
    JB = {s: job(po, f'p4-pubfm0-{s}', s) for s in (511, 512, 513)}; R = {s: REC(po, JB[s], s) for s in (511, 512, 513)}; assert all(r['arm'] == 'PUBFM0' and r['seed'] == s and not r['dry'] for s, r in R.items()), 'REFUSED: not the 3 filed PUBF-M0 runs'
    L = {s: float(r['train_loss']) for s, r in R.items()}; B = dict(band=statistics.stdev(L.values()), losses=L, records={s: md5f(f'{po}/{JB[s]}/out/T3__PUBFM0__0B__s{s}.json') for s in R}, jobs=JB,
             rule="(255e) fb750415 section 1: band = SD (ddof 1) of PUBF-M0's final train loss over its 3 seeds, filed before the replay output is opened", code=md5f(os.path.abspath(__file__)), when=time.strftime('%F %T'))
    json.dump(B, open(out, 'w'), indent=1); print('BAND', B['band'], L, out, md5f(out), flush=True)
def klass(po, bf, bm, out):
    md5f(bf) == bm or sys.exit('REFUSED: band file is not the posted md5'); os.path.exists(out) and sys.exit('REFUSED: output exists'); B = json.load(open(bf))
    ja, jb = B['jobs']['511'], job(po, 'p4-pubfm0-511r', 511); a, b = REC(po, ja, 511), REC(po, jb, 511); md5f(f'{po}/{ja}/out/T3__PUBFM0__0B__s511.json') == B['records']['511'] or sys.exit('REFUSED: s511 record changed since the band')
    diff = {k: (a.get(k), b.get(k)) for k in INPUTS + VALUES if a.get(k) != b.get(k)}; gap = abs(float(b['train_loss']) - float(a['train_loss']))
    cls = 'PASS' if a['weights'] == b['weights'] and not diff else 'NONDETERMINISM' if not diff and gap <= B['band'] else 'FAULT'
    side = {k: (a.get(k), b.get(k)) for k in ('torch', 'gpu', 'precision', 'threads', 'device')}; hs = dict(s511=host(po, ja), s511r=host(po, jb))
    R = dict(cls=cls, jobs=(ja, jb), weights=(a['weights'], b['weights']), loss=(a['train_loss'], b['train_loss']), gap=gap, band=B['band'], band_file=bm, input_md5_diff=diff, beside=side, beside_differ=[k for k, v in side.items() if v[0] != v[1]],
             hosts=hs, hosts_differ=hs['s511'] != hs['s511r'], rule='(255e) fb750415 section 1', code=md5f(os.path.abspath(__file__)), when=time.strftime('%F %T'))
    json.dump(R, open(out, 'w'), indent=1); print(cls, json.dumps({k: R[k] for k in ('gap', 'band', 'input_md5_diff', 'beside_differ', 'hosts_differ')}), out, md5f(out), flush=True)
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['band'] and len(a) == 3: band(*a[1:])
    elif a[:1] == ['class'] and len(a) == 5: klass(*a[1:])
    else: sys.exit(__doc__)
