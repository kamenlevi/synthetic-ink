import torch, collections, json
for f in ('public_models/dinovol_9.6um/teacher_305k.pt', 'public_models/dinovol_8um/teacher_step_640000.pt'):
    print('\n#####', f); o = torch.load(f, map_location='cpu', weights_only=True, mmap=True); print('top keys', list(o))
    t = o.get('teacher', o.get('model', o)); g = collections.Counter(); seen = {}
    for k, v in t.items():
        if isinstance(v, torch.Tensor):
            p = (v.untyped_storage().data_ptr() + v.storage_offset() * v.element_size(), tuple(v.shape)); q = '.'.join(k.split('.')[:2]); 
            if p in seen: continue
            seen[p] = 1; g[q] += v.numel()
    print('weights by part (copies counted once), M:', {k: round(v/1e6, 2) for k, v in g.most_common(14)}); print('backbone total M:', round(sum(v for k, v in g.items() if k.startswith('backbone'))/1e6, 2))
    c = o.get('config', {}); m = c.get('model', {}); print('run', c.get('output_dir'), 'step', o.get('step')); print({k: m.get(k) for k in ('model_type','embed_dim','depth','num_heads','patch_size','mlp_ratio','swiglu_mlp','embedding_type','deeper_embed_stage_channels','global_crops_size')})
    print('label-like settings:', {k: v for k, v in c.items() if any(w in k for w in ('object','point','superv','ink'))})
    D = c.get('dataset', {}); 
    for d in D.get('datasets', []): print('  ', d.get('sample_id'), d.get('pixel_size_um'), 'level', d.get('volume_scale'), '| extra:', sorted(k for k in d if k not in ('sample_id','pixel_size_um','scan_location','volume_path','volume_scale')), '|', [str(v)[-150:] for k, v in d.items() if 'ink' in k][:3])
