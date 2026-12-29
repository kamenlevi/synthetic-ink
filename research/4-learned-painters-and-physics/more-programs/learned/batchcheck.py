"""After the chain: does scoring 2 crops at a time instead of 4 change a reader's answer? (seed 511 used 4)"""
import sys, torch, numpy as np; sys.path.insert(0, 'LABS/learned/code'); import proof as P
torch.set_num_threads(3); m, px = P.reader(511); X, M = P.T.load('B'); pk = P.picked(M)[:2]; Y = np.load(f'{P.ROOT}/big/Y_B.npy', mmap_mode='r'); d = 0
for j, i in enumerate(pk):
    a, b = M['st'][i]; x = (torch.from_numpy(np.array(Y[j])).float() - a) / b
    with torch.no_grad(): d = max(d, float((torch.sigmoid(torch.cat([m(q) for q in x.split(4)])) - torch.sigmoid(torch.cat([m(q) for q in x.split(2)]))).abs().max()))
print('largest pixel difference, batches of 4 against 2:', d)
