"""distance of every arm from moved real ink, property by property, in units of the letter-to-letter spread of real ink (TUNE sets mean and spread) | TUNE / CHECK"""
import sys; sys.argv=['x']; import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('statread.py').read())
mu=r0[:,ix['own']].mean(0); sd=r0[:,ix['own']].std(0)+1e-3; print(f'{"":24s}'+''.join(f'{a:>11s}' for a in show))
for c,n in enumerate(cols): print(f'{n:24s}'+''.join('%11s'%'/'.join('%.1f'%((q[0][:,ix[a],c].mean()-mu[c])/sd[c]) for q in A) for a in show))
