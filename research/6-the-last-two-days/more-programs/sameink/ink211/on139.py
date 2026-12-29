"""on139.py PROGRAM ARGS : one of my programs for B211, word for word, on the bank of strangers (B139, answers run/b139-*)"""
import sys; D='LABS/sameink/ink211/'; p=sys.argv[1]; s=open(D+p).read(); n=s.count('SAMEINK/B211/'); assert n>=1; s=s.replace('SAMEINK/B211/','SAMEINK/B139/').replace('b211-','b139-'); sys.argv=[p]+sys.argv[2:]; exec(compile(s,p,'exec'))
