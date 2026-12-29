"""manifest_d3.py: md5 of every program, input and stored map of test D3 -> out/MANIFEST_D3.txt; final_d3.py checks each line before it opens a label"""
import hashlib,glob,os; H='LABS/inkphysics'; os.chdir(H)
def md(f):
    h=hashlib.md5()
    with open(f,'rb') as x: [h.update(b) for b in iter(lambda:x.read(1<<24),b'')]
    return h.hexdigest()
F=[f'code/{n}.py' for n in ('final_d3','num_maps','maps_NN','feat_NN','lots','overlapNN','manifest_d3','net','numnet','bench','feats','patch','pub','hosts','net_lesson','net_lesson2','ink','kernel','dev_add','dev_w','dev_pix')]+['code/queue_d3.zsh','code_as_filed_D1/fineink_D1b.py']+[f'out/{n}' for n in ('LISTNN.json','UP_PLACES.json','UP_LIST.json','LOTS_D3.json','OVERLAPNN.json','OPEN_WINDOWS.json','LOOK_a.npz','HOSTMEAN.npz')]+sorted(glob.glob('big/UNN/*.npz'))+sorted(glob.glob('big/N/sNN_*.npy'))+[f'big/N/net_{n}.pt' for n in ('real_1','real_2','real_3','real_4','realb_1','realb_2','realb_3','calc2_1','calc2_2','calc2_3','calc2_4','calc2f_1')]
open('out/MANIFEST_D3.txt','w').write('\n'.join(f'{md(f)} {f}' for f in F)); n=len(glob.glob('big/N/sNN_*.npy')); print(len(F),'files,',n,'maps,',len(glob.glob('big/UNN/*.npz')),'windows with features;',md('out/MANIFEST_D3.txt'))
