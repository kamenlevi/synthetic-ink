"""peek_public.py: what is inside the two public files. weights_only=True: torch refuses to run any code stored in them. Nothing is executed or built."""
import torch, collections, sys, json
def walk(o, p='', d=0):
    if isinstance(o, torch.Tensor): return
    if isinstance(o, dict):
        t = [v for v in o.values() if isinstance(v, torch.Tensor)]
        if len(t) > 5: print(f'{p or "/"}: {len(t)} tensors, {sum(q.numel() for q in t)/1e6:.1f} M numbers, {collections.Counter(str(q.dtype) for q in t)}'); return
        for k, v in o.items():
            if isinstance(v, (dict, list)) and d < 6: walk(v, f'{p}/{k}', d + 1)
            else: print(f'{p}/{k} =', str(v if not isinstance(v, torch.Tensor) else tuple(v.shape))[:300])
    elif isinstance(o, list): print(f'{p} = {str(o)[:1500]}')
for f in ('public_models/dinovol_9.6um/teacher_305k.pt', 'public_models/dinovol_8um/teacher_step_640000.pt'):
    print('\n#####', f)
    try: o = torch.load(f, map_location='cpu', weights_only=True, mmap=True)
    except Exception as e: print('REFUSED:', str(e)[:600]); continue
    walk(o)
    def find(x):
        if isinstance(x, dict):
            t = {k: v for k, v in x.items() if isinstance(v, torch.Tensor)}
            if len(t) > 5: return t
            for v in x.values():
                r = find(v)
                if r: return r
    t = find(o); ks = list(t); print('first and block-0 tensors:'); [print('   ', k, tuple(t[k].shape), t[k].dtype) for k in ks if '.0.' in k or 'blocks' not in k][:40]; print('   blocks:', len({k.split('blocks.')[1].split('.')[0] for k in ks if 'blocks.' in k}))
