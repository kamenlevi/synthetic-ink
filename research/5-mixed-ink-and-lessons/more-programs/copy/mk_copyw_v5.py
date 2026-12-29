"""copyw_v4.py 386b4255 -> copyw_v5.py: the checker's line (HOLD of 23 Dec 19:31:13): px from outside a turned crop take the open/closed of the crop's edge, not 'closed'"""
import hashlib; H='LABS/copy'; s=open(f'{H}/copyw_v4.py').read(); assert hashlib.md5(s.encode()).hexdigest()=='386b4255dcf5124fb83ec89894fc631b'
a="near(n.astype(np.uint8), 0).astype(bool), near(open_, 0)"; assert s.count(a)==1; s=s.replace(a,"near(n.astype(np.uint8), 0).astype(bool), cv2.remap(open_, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)")
open(f'{H}/copyw_v5.py','w').write(s); print('copyw_v5.py', hashlib.md5(s.encode()).hexdigest())
