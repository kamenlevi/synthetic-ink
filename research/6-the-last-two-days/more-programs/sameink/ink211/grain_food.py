"""grain_food.py FOOD .. : the judge's grain10.py, word for word, on the named foods (the test rules, section 3: bare over ink inside a window must lie between .97 and 1.05)"""
import sys; s=open('LABS/checks/work/look0211/ink211/grain10.py').read(); a="('own_PLACE_A', 'made_PLACE_A', 'own_PLACE_B', 'own_PLACE_C')"; assert s.count(a)==1; exec(s.replace(a,repr(tuple(sys.argv[1:]))))
