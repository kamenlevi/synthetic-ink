""""""
RATE = .90; K = 19200; S = .0465; H = .32 * 16 / 34; D = (.55 - 2 * S * 33 / 16) / 2 * 16 / 33; GBW = .0723
print(f'seconds a step at 16 crops: today {S:.3f}, 10 M {D:.3f}, 107 M {H:.3f}; minutes a training: {S*K/60:.0f}, {D*K/60:.0f}, {H*K/60:.0f}')
def size(n, win, arms, note):
    sec = sum(dict(s=S, D=D, H=H)[a] for a in arms) * 1.15; tr = sec * K / 60; gb = win * GBW + 3; best, slow = gb * 1000 / 180 / 60, gb * 1000 / 90 / 60; e = 14 + 3 + best + win * 1.5 / 11 / 60 * .3 + tr + 5; w = 14 + 5 + 1.1 * (slow + 1.15 * tr) + 10 + 5; ex = 3 * e * RATE / 60 + .6; wo = 3 * w * RATE / 60 + .6 + .6
    print(f'{n:7s} {win} windows, {gb:.0f} GB down, pack {win*18.9e-3:.0f} GB | training {tr:.0f} min | machine expected {e:.0f} min, limit {w-10:.0f} min | 3 machines ${ex:.2f} expected, ${wo:.2f} worst | {note}')
size('SMALL', 1300, 'ss', 'P0 and 33x, today reader'); size('MIDDLE', 5200, 'sssDH', 'P0, 9x, 128x, + 10 M, + 107 M'); size('LARGE', 5200, 'ss' * 2 + 'DD' + 'HH', 'P0, 128x, + 10 M, + 107 M, all twice as long')
