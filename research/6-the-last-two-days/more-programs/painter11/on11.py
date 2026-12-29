"""on11.py PROGRAM ARGS : towin.py / score2.py word for word on the painter's rows (bank B139T, answers run/b13T-*)"""
import sys; D='LABS/sameink/ink211/'; p=sys.argv[1]; s=open(D+p).read(); assert s.count('SAMEINK/B211/')>=1; s=s.replace('SAMEINK/B211/','SAMEINK/B139T/').replace('b211-','b13T-'); sys.argv=[p]+sys.argv[2:]; exec(compile(s,p,'exec'))
