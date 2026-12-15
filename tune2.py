from models import *
import json,time
import time; T=time.time()
X=mat(fit); best=json.load(open('best1.json'))
B=ease_B(X,800)
# 1) pembobotan kebaruan pada riwayat pengguna saat skoring
top=(0,None)
for a in [0.05,0.1,0.2,0.4]:
    for tau in [3,6,12,25,50,100]:
        S=np.asarray(hist(fit,a,tau)@B); m=met(ranks(S,val_c))
        if m[1]>top[0]: top=(m[1],m,dict(a=a,tau=tau),S)
print('tease',top[1],top[2],flush=True); np.save('val_tease.npy',top[3]); best['tease']=[list(map(float,top[1])),top[2]]
# 2) iALS
ib=[0,None]
for d,al,reg in [(32,2,5),(64,1,5),(64,3,10),(64,10,30),(64,0.3,3),(128,1,10),(128,0.3,5)]:
    def cb(it,S):
        if it in (6,10,15):
            m=met(ranks(S,val_c)); print(d,al,reg,it,m,flush=True)
            if m[1]>ib[0]: ib[0]=m[1]; ib[1]=(m,dict(d=d,alpha=al,reg=reg,iters=it)); np.save('val_ials.npy',S.astype(np.float32))
    t=time.time(); ials(X,d,al,reg,15,cb=cb); print(time.time()-t,flush=True)
    best['ials']=[list(map(float,ib[1][0])),ib[1][1]]; json.dump(best,open('best1.json','w'))
    if time.time()-T>200: break
