"""cpu_ref.py: 3 windows at home depth on the processor -> CPU_REF.npz; the card's answers are held against these"""
import os, sys, time; os.environ['OMP_NUM_THREADS'] = '1'; sys.dont_write_bytecode = True; import numpy as np, torch; torch.set_num_threads(1); H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = ['LABS/checks/work/runon/studio']; import studio as S
p = np.load(f'{H}/PRICE_PLAN.npz')['p'][:3]; W = S.weights('cpu', torch.float32); A = []; t = time.time()
for n, j, y, x in p:
    v = np.load(f'{H}/pub/P139_{n:02d}.npz')['v28'][6:22, y - 16:y + 112, x - 16:x + 112].copy()
    with torch.inference_mode(): A.append(S.net(torch.from_numpy(v)[None].float().clamp_(0, 200).div_(255), W)[0, 16:112, 16:112].numpy())
import resource; np.savez(f'{H}/CPU_REF.npz', a=np.stack(A), p=p); print('3 windows', round((time.time() - t) / 3, 1), 's each, memory %.2f GB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9))
