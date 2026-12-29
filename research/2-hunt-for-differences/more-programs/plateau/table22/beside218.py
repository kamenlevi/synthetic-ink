"""(218) section 3 beside printout, from the frozen outputs only (no new test): per sheet-side row and the sheet-side sum: band, half-width (resolution), MDP = half-width / real's point, the paired 'missing -6..-2' response; FE3's values on 512 / 511."""
import json, hashlib
H = 'LABS/plateau/table22/out'; md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
B = json.load(open(f'{H}/BANDS_v22.json')); C = json.load(open(f'{H}/CONTROLS_v22.json')); T = {s: {r['row']: r for r in json.load(open(f'{H}/TABLE22_FE3p0v22_{s}.json'))['new_rows']} for s in (512, 511)}
rows = [f'depth o={o:+d} (E4)' for o in range(-6, -1)] + ['papyrus-side sum (depth -6..-2, E4) [BESIDE, not graded]', 'integrated dose (depth sum -6..+4, E4)']
L = [f'(218) 3 BESIDE: BANDS_v22 {md5(f"{H}/BANDS_v22.json")}, CONTROLS_v22 {md5(f"{H}/CONTROLS_v22.json")}, TABLE22 512 {md5(f"{H}/TABLE22_FE3p0v22_512.json")}, 511 {md5(f"{H}/TABLE22_FE3p0v22_511.json")}',
     'SHEET SIDE = negative offsets. MDP = band half-width / real point: the plateau (as a multiple of real\'s point) whose complete absence a row could just flag. For the integrated dose, the sheet-side share of real\'s point is printed instead.', '']
for nm in rows:
    b = B[nm]; hw = (b['hi'] - b['lo']) / 2; c = C['rows'][nm]; pa = c['paired']
    m = f'MDP {hw / b["v"]:.2f}x real point' if 'integrated' not in nm else f'removing real\'s whole sheet side (-{B["papyrus-side sum (depth -6..-2, E4) [BESIDE, not graded]"]["v"]:.3f}) = {B["papyrus-side sum (depth -6..-2, E4) [BESIDE, not graded]"]["v"] / hw:.2f} x half-width'
    L.append(f'{nm.split(" [")[0]:40s} | real {b["v"]:+.4f} [{b["lo"]:+.4f}, {b["hi"]:+.4f}] half-width {hw:.4f} | {m} | paired missing -6..-2 {pa[0]:+.4f} [{pa[1]:+.4f}, {pa[2]:+.4f}] {c["word"]} | FE3 512 {T[512][nm]["paint"]:+.4f}, 511 {T[511][nm]["paint"]:+.4f}')
open(f'{H}/BESIDE_218.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
