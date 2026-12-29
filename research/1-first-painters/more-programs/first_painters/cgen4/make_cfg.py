""""""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen_cgen4 as g
c0, c1, rule, bank, dev, out = sys.argv[1:7]; bank = os.path.abspath(bank); S = g._S; b = json.load(open(f'{S}/configs/v06_rep_fixop.json')); keep = ('mode', 'seed', 'strength_mix', 'units_per_window', 'amp_jitter_sd', 'rot_deg_sd', 'rot90', 'flip', 'letter_scale', 'min_allow', 'gap_px', 'depth_shift', 'surf_src', 'surf_dst', 'layout', 'row_period', 'col_gap')
c = {k: b[k] for k in keep}; c.update(bank=bank, bank_index_md5=g.file_md5(f'{bank}/INDEX.json'), sig=f'{bank}/SIG.json', sig_md5=g.file_md5(f'{bank}/SIG.json'), ckpts=[os.path.abspath(q) for q in (c0, c1)], ckpt_md5s=[g.file_md5(q) for q in (c0, c1)], bank_rule=rule, device=dev, dry_ckpt='--dry' in sys.argv, cache_dir=f'{S}/data/cgen4/cache')
for k in ('ink', 'blank'): json.dump(dict(c, content=k), open(f'{out}_{k}.json', 'w'), indent=1); print(k, f'{out}_{k}.json', 'cfg md5', g.cfg_md5(dict(c, content=k)))
