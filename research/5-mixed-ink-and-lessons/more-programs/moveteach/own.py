"""own.py (lab moveteach): two mends for food.py d67ff8cf's 0139 folders, used by food_pack.py and food_0139.py.
read_(NAME, windows)  px that the scan behind 0139's public label map really holds, 2 cells of 16 px taken off at its edge (lab real3 22 Dec 15:51:11, real3b/LABELSCAN_0139.npz 95acf0ad): outside it 'bare' means only that nobody looked
plan2(F)              food.py's plan, word for word, but the bare patch of a letter comes from the letter's OWN window if there is room, else from its own piece, else from anywhere (t_depth.py: patches from other pieces make ink stand out about twice as much in layers 0 to 7 as it does beside its own papyrus)"""
import json, inspect, hashlib, numpy as np, cv2
LS = 'LABS/real3b/LABELSCAN_0139.npz'


def read_(kind, names):
    assert hashlib.md5(open(LS, 'rb').read()).hexdigest() == '95acf0adb6e25881bfdd009b9aa22da3', 'LABELSCAN changed'; Z = np.load(LS); o = {}
    if kind == 'new213': row = {q['name']: i for i, q in enumerate(json.load(open('DISK/Prizes/atra9/new213/names.json')))}
    else: K = json.load(open('DISK/Prizes/freegpu/pack1_KEY.json')); row = by_name(K)
    for w in names: a = np.unpackbits(Z[f'{kind}_{row[w]}'], axis=-1)[:64, :64].astype(np.uint8); a = cv2.erode(np.pad(a, 1, mode='edge'), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_REPLICATE)[1:-1, 1:-1]; o[w] = np.kron(a, np.ones((16, 16), np.uint8)).astype(bool)
    return o


def by_name(K):
    """lab freegpu's key of pack1: {'names': {'0:row': window}} -> window: row in part 0 (0139's; the painter lab 15:54:07: go by the name, the store's own row is another)"""
    return {v: int(k[2:]) for k, v in K['names'].items() if k.startswith('0:')}


def plan2(F, piece):
    """piece: window -> name of its piece"""
    s = inspect.getsource(F.plan); a = "        for _ in range(80):\n            w = WIN[int(r.integers(len(WIN)))]; c ="; assert s.count(a) == 1
    s = s.replace(a, "        own = S.L[p['k']]['win']; same = [v for v in WIN if PIECE[v] == PIECE[own] and v != own]\n        for t in range(100):\n            w = own if t < 6 else same[int(r.integers(len(same)))] if same and t < 40 else WIN[int(r.integers(len(WIN)))]; c =", 1); G = dict(F.__dict__); G['PIECE'] = piece; exec(s, G); return G['plan']
