"""copyw_v5.py 6d7be6eb -> copyw_v6.py: FORM D, wide windows. The LIST may say "window": 256: then a crop is a window of 256 px of which the inner 224 teach, an update holds 4 of them (one a part) in place of 16, and a plan row is one such window. Without that word nothing changes"""
import hashlib; H='LABS/copy'; s=open(f'{H}/copyw_v5.py').read(); assert hashlib.md5(s.encode()).hexdigest()=='6d7be6eb21513cfe66f91a06c157a799'
def r(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a[:80]); s=s.replace(a,b)
r("  pull=own | fast  ",'  "window": 256 in the LIST (not a switch of the line)   FORM D: a crop is a window of 256 px, its inner 224 teach, an update holds 4 of them in place of 16\n  pull=own | fast  ')
r("T, IN, RIM, NEAR = 128, 96, 16, (12, 32)","T, IN, RIM, NEAR = 128, 96, 16, (12, 32); CROPS = 16\ndef window(t):\n    \"\"\"128: 16 crops an update, 4 a part. 256: 4 crops an update, 1 a part\"\"\"\n    global T, IN, CROPS; assert t in (128, 256), 'window: 128 or 256'; T, IN, CROPS = t, t - 2 * RIM, {128: 16, 256: 4}[t]")
r("len(s.plan) % 16 == 0, 'plan: form'","len(s.plan) % CROPS == 0, 'plan: form'")
r("food.plan[16 * j:16 * j + 16]","food.plan[CROPS * j:CROPS * j + CROPS]")
r("s.dressed([a[4 * j:4 * j + 4] for a in b], dev)","s.dressed([a[(CROPS // 4) * j:(CROPS // 4) * (j + 1)] for a in b], dev)")
r("for i in range(0, len(rows), 4): x, y, w = s.dressed(food.crops(rows[i:i + 4]","for i in range(0, len(rows), CROPS // 4): x, y, w = s.dressed(food.crops(rows[i:i + CROPS // 4]")
r("def order(plan, again=None, space=48, crops=16, frames=None):","def order(plan, again=None, space=48, crops=None, frames=None):")
r("W = again or {}; bad = []; q = plan.reshape(-1, crops, 8); two = np.sort(q[..., 6] * 2 + q[..., 7], 1); (two == np.repeat(np.arange(8), crops // 8)).all()","crops = crops or CROPS; W = again or {}; bad = []; g = max(crops, 8); q = plan[:len(plan) // g * g].reshape(-1, g, 8); two = np.sort(q[..., 6] * 2 + q[..., 7], 1); (two == np.repeat(np.arange(8), g // 8)).all()")
r("check(listfile, at); food = Food(J, at); K = how['updates']; assert len(food.plan) >= 16 * K, f'the plan holds {len(food.plan) // 16} updates, the run wants {K}'","check(listfile, at); window(int(J.get('window', 128))); food = Food(J, at); K = how['updates']; assert len(food.plan) >= CROPS * K, f'the plan holds {len(food.plan) // CROPS} updates, the run wants {K}'")
r("order(food.plan[:16 * K], again","order(food.plan[:CROPS * K], again")
r("plan='record/PLAN.npy: row 16 k + j is crop j of update k:","plan=f'record/PLAN.npy: row {CROPS} k + j is crop j of update k:")
open(f'{H}/copyw_v6.py','w').write(s); print('copyw_v6.py', hashlib.md5(s.encode()).hexdigest())
