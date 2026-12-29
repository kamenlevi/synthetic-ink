"""lab p4build: index of the built Paris4 windows for lab fe3host (the lead 12:4x / (240)): segment, half, place (PROXIMITY fusions applied), window boxes and file paths. No letter, no count.
Boxes: canvas = 9.362 um resampled canvas (rows y0..y0+1023, cols x0..x0+1023); level2 / level0 = the source pixel ranges the window maps to (pixel centres, VS / 9.6 and VS / 2.4).
Files per window: <T9>/build/<seg>/<win>_sv.npy (17 x 1024 x 1024, layers 6..22), _pap.npy (packed bits, 1024 x 128), _lab.npy (uint8: bit 0 hand ink label, bit 1 supervised; nearest from level 2),
"""
import json, os, hashlib
H = os.path.dirname(os.path.abspath(__file__)); T9 = 'DISK/paris4_places'; VS = 9.362
LAB = 'DISK/Prizes_archive/Prizes_vesuvius_research_gp_pilot_regrow_DESIGN_1128_AHX_ideas_1203_O91_disk1215b/inksrc/dl_labels/PHercParis4/segments/{}/ink-labels/2.4um-volume-PLACE/20260918'
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
B = json.load(open(f'{H}/BUILD.json')); X = json.load(open(f'{H}/PROXIMITY.json')); comp = {w['win']: w['place'] for w in B['windows']}
for a, b in X['fused']:                                                                                     # union as p4_count.py does (snapshot both labels first; skeptic 16:4x)
    ca, cb = comp[a], comp[b]
    for k in comp:
        if comp[k] == cb: comp[k] = ca
box = lambda c0, s: [round((c0 + .5) * s - .5, 2), round((c0 + 1023 + .5) * s - .5, 2)]
rows = [dict(win=w['win'], seg=w['seg'], half=w['half'], place=comp[w['win']], dropped=w['win'] in X['dropped'], canvas_box=dict(y=[w['y0'], w['y0'] + 1023], x=[w['x0'], w['x0'] + 1023]),
             level2_box=dict(y=box(w['y0'], VS / 9.6), x=box(w['x0'], VS / 9.6)), level0_box=dict(y=box(w['y0'], VS / 2.4), x=box(w['x0'], VS / 2.4)),
             sv=f"{T9}/build/{w['seg']}/{w['win']}_sv.npy", pap=f"{T9}/build/{w['seg']}/{w['win']}_pap.npy", lab=f"{T9}/build/{w['seg']}/{w['win']}_lab.npy", miss=f"{T9}/build/{w['seg']}/{w['win']}_miss.npy", lab_bits='bit 0 (lab & 1) hand ink, bit 1 (lab & 2) supervised', teacher=f"{T9}/build/{w['seg']}/teacher_9362.npy",
             pack_index=w['index'], md5_sv17=w['md5_sv17'], md5_t=w['md5_t'], inklabels_zarr=LAB.format(w['seg']) + '/inklabels.zarr', supervision_zarr=LAB.format(w['seg']) + '/supervision.zarr') for w in B['windows']]
json.dump(dict(what='Paris4 built windows (lab p4build); halves by SPLIT_RULE e2353b5e; TRAIN-half use only for (240): a window of half X is train for cell X-bar', build=md5(f'{H}/BUILD.json'), proximity=md5(f'{H}/PROXIMITY.json'),
               pack=f'{T9}/build/pack', windows=rows), open(f'{H}/P4_INDEX_v2.json', 'w'), indent=1); print('P4_INDEX_v2.json', md5(f'{H}/P4_INDEX_v2.json'), len(rows), 'windows')
