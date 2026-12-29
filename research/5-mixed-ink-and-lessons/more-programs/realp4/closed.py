"""closed.py (lab realp4): the Paris 4 places a new training window must stay away from, as surface points. Geometry only: window boxes from lab p4build's index (all 399 built windows: both halves, dropped ones and the odd V4FIT places included). No letter, label, map or score is opened."""
import json, collections
J = json.load(open('LABS/p4build/P4_INDEX.json')); W = J['windows']
def boxes():
    """piece -> list of (name, half, dropped, y0, y1, x0, x1) in level-0 px of that piece's canvas"""
    D = collections.defaultdict(list)
    for w in W: b = w['level0_box']; D[w['seg']].append((w['win'], w['half'], w['dropped'], *b['y'], *b['x']))
    return D
if __name__ == '__main__':
    D = boxes(); print(len(W), 'windows on', len(D), 'pieces', {k: len(v) for k, v in D.items()})
