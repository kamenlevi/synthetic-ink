"""Route B for the painter screen (NOT RELEASED without the judge's test rules): read it with the seeds that are complete, if the two lost ones (0B 33, 1B 45) are not repeated. Nothing in the scorer, the reader or the rule changes; only the list of seeds they expect.


       part_screen.py score PODROOT NEWROOT PACK LIST_ea1 OUT [score_pod.py's options]        NEWROOT = a folder of links to the complete seeds' files, made here; score_pod.py sees only that
       part_screen.py read PODROOT DIR LIST_ea1.json OUT.json"""
import glob, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import screen2d as S
def whole(root):
    h = {}
    for f in glob.glob(f'{root}/*/out/T2D__*.json'): _, a, c, s = os.path.basename(f)[:-5].split('__'); h.setdefault((c, int(s[1:]), os.path.dirname(f)), set()).add(a)
    o = {c: {} for c in S.CELLS}
    for (c, s, d), a in sorted(h.items()):
        if a == set(S.ARMS) and s in S.SEEDS[c]: assert s not in o[c], f'REFUSED: seed {s} complete twice'; o[c][s] = d
    n = min(map(len, o.values())); assert n >= 3, f"REFUSED: 'not completed', complete seeds { {c: sorted(v) for c, v in o.items()} }"; return {c: {s: v[s] for s in sorted(v)[:n]} for c, v in o.items()}
def links(W, new):
    """"""
    os.makedirs(new); L = [(d, c, s) for c in W for s, d in W[c].items()]
    for d, c, s in L:
        o = f'{new}/{c}_s{s}/out'; os.makedirs(f'{o}/weights'); os.symlink(os.path.abspath(f'{d}/RESULT_T2D.json'), f'{o}/RESULT_T2D.json')
        for a in S.ARMS: n = f'T2D__{a}__{c}__s{s}'; os.symlink(os.path.abspath(f'{d}/{n}.json'), f'{o}/{n}.json'); os.symlink(os.path.abspath(f'{d}/weights/{n}.pt'), f'{o}/weights/{n}.pt')
def main():
    W = whole(sys.argv[2]); S.SEEDS = {c: tuple(v) for c, v in W.items()}; n = {c: len(v) for c, v in S.SEEDS.items()}; print('INCOMPLETE SET, seeds used:', S.SEEDS, '=', sum(n.values()) * len(S.ARMS), 'runs; the plan was 5 seeds in each cell', flush=True)
    if sys.argv[1] == 'score': import score_pod as Q; links(W, sys.argv[3]); sys.argv = ['score_pod.py', *sys.argv[4:6], sys.argv[3], *sys.argv[6:]]; Q.main()
    elif sys.argv[1] == 'read': import read_screen2d as Q; sys.argv = ['read_screen2d.py', *sys.argv[3:]]; Q.main()
    else: assert sys.argv[1] == 'seeds'
if __name__ == '__main__': main()
