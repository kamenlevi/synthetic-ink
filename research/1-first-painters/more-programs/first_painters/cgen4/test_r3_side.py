""""""
import sys, importlib.util, argparse, json; S = 'LABS/first_painters/'; sys.argv, cfg = ['r3_v2.py'], sys.argv[1]
sys.path.insert(0, f'{S}/code'); sp = importlib.util.spec_from_file_location('r3v2', f'{S}/code/r3_v2.py'); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); c = json.load(open(cfg))
o = m.synth_side(argparse.Namespace(gen=f'{S}/code/cgen4/gen_cgen4.py', config=cfg, bank=None, sig=None, device='cpu', threads=6, dry=True, n_crops=2, mode='run'), mix=c['strength_mix'])
print('crops', o['n_crops'], 'units', o['n_units'], [(u['target'], u['model'], round(u['sx'], 3), u['M_px']) for q in o['crops'] for u in q['units']], 'config md5', o['config_md5_shipping'], 'gen', o['gen_manifest']['gen_version'])
