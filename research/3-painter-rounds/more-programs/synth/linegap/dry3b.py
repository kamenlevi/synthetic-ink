"""dry run of beside3.strict() on the made-up files of dry3.py"""
import sys, json, shutil; sys.path.insert(0, 'LABS/synth/linegap'); import beside3 as b
SB = sys.argv[1]; b.HERE = b.T3 = SB; b.strict(f'{SB}/GO')
try: b.strict(f'{SB}/GO')
except SystemExit: print('refused a second time: OK')
