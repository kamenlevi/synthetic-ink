"""big_size.py (lab scale128): weights and work of a brick-reading transformer, by formula. Crop 16 layers x 128 x 128; bricks of 4 layers x 8 x 8 px = 4 x 16 x 16 = 1,024 a crop."""
def big(d, n, tok=1024, refs=0, r=8/3): w = n * (4*d*d + 3*d*int(d*r)); t = tok + refs; return w/1e6, (t*w + n*2*t*t*d)/1e9 * tok/ t
G4090 = 82.6e12/2          # multiply-adds a second, half precision, on paper
for nm, d, n in (('small', 384, 12), ('base', 768, 12), ('100M+', 864, 12), ('100M+ deep', 768, 16), ('dinovol', 864, 24)):
    w, g = big(d, n); step = 32*3*g*1e9; print(f'{nm:11s} {w:6.0f} M weights  {g:6.1f} GMAC a crop = {g/1.73:4.0f} x today | s a step (32 crops) at 25-45 % of paper speed: {step/(.45*G4090):.2f}-{step/(.25*G4090):.2f} | 614,400 steps: {614400*step/(.45*G4090)/3600:.0f}-{614400*step/(.25*G4090)/3600:.0f} h, ${.89*614400*step/(.45*G4090)/3600:.0f}-{.89*614400*step/(.25*G4090)/3600:.0f} a start')
for d in (1, 4, 16, 64, 128): print(f'{d:3d}x: {d*4800*32*1024/1e9:6.2f} billion bricks seen = {d*4800*32*1024/107e6:6.1f} per weight of a 107 M model, {d*4800*32*1024/.515e6:9.0f} per weight of today\'s')
