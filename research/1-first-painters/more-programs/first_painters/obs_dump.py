"""Runs the UNEDITED code/obs.py (runpy, same argv; its OUT.json is unchanged) and then writes OUT.cues.json: per-crop forensic cue rows
(obs F_CUE: bp, empty_bins, edge_grad, hp_slope, hp_mlogP, depth_of_max) with kind / bin / segment, for report-only summaries (dev tags only)."""
import sys, os, json, runpy
import numpy as np
OBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'obs.py')
sys.argv = [OBS] + sys.argv[1:]; G = runpy.run_path(OBS, run_name='__main__')
out = G['A'].out; F = G.get('F_CUE')
if F is not None:
    rows = [dict(kind=str(k), st=str(s), seg=str(g), cue=[None if np.isnan(v) else float(v) for v in f]) for k, s, g, f in zip(G['KIND'], G['ST'], G['SEGA'], F)]
    json.dump(dict(obs_out=out, cue_names=['bp_noise_ratio', 'empty_bins', 'edge_grad', 'hp_slope', 'hp_mlogP', 'depth_of_max'], rows=rows),
              open(out[:-5] + '.cues.json', 'w'))
