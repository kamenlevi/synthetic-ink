import sys, json, time; sys.path.insert(0, 'code'); from tifhead import H, rng; import urllib.request, urllib.parse; from concurrent.futures import ThreadPoolExecutor
g = lambda k: urllib.request.urlopen(urllib.request.Request(H + urllib.parse.quote(k), headers={'User-Agent': 'generic-client'}), timeout=60).read()
for s in ('PLACE-PLACE-068', 'PLACE-PLACE-068'):
    z = f'PHercParis4/segments/{s}/surface-volumes/2.4um-0.22m-78keV-volume-PLACE.zarr/'; a = json.loads(g(z + '.zattrs')); print(s, [(d['path'], d['coordinateTransformations'][0]['scale']) for d in a['multiscales'][0]['datasets']], 'canvas', a.get('canvas_size'))
    for l in '02345': q = json.loads(g(z + l + '/.zarray')); print(l, q['shape'], q['chunks'], q['compressor'], q['dtype'], q.get('dimension_separator'))
