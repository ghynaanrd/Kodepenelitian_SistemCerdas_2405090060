from models import *
import json
X=mat(fit); best=json.load(open('best1.json'))
top=(0,)
for lam in [400,800]:
    B=ease_B(X,lam)
    for a in [0,0.02,0.05,0.1]:
        for tau in [1.5,3,4.5,6,9]:
            S=np.asarray(hist(fit,a,tau)@B); m=met(ranks(S,val_c))
            if m[1]>top[0]: top=(m[1],m,dict(lam=lam,a=a,tau=tau),S)
print('tease',top[1],top[2],flush=True); np.save('val_tease.npy',top[3]); best['tease']=[list(map(float,top[1])),top[2]]
tt=(0,)
L=hist(fit,0,1.0); L2=hist(fit,0,3.0)
for win in [1,3,5,10]:
    for beta in [0,0.25,0.5]:
        T=trans(fit,win,beta)
        for tau,H in [(1,L),(3,L2)]:
            S=np.asarray(H@T); m=met(ranks(S,val_c))
            if m[1]>tt[0]: tt=(m[1],m,dict(win=win,beta=beta,tau=tau),S)
print('trans',tt[1],tt[2]); np.save('val_trans.npy',tt[3]); best['trans']=[list(map(float,tt[1])),tt[2]]
json.dump(best,open('best1.json','w'))
def combo(names,grid=np.arange(0,1.01,0.1)):
    Z={n:zs(np.load(f'val_{n}.npy'),val_c) for n in names}
    out=(0,)
    import itertools
    for w in itertools.product(grid,repeat=len(names)):
        if abs(sum(w)-1)>1e-6: continue
        x=sum(wi*Z[n] for wi,n in zip(w,names))
        r=(x[:,1:]>x[:,:1]).sum(1); m=met(r)
        if m[1]>out[0]: out=(m[1],m,{n:round(float(wi),2) for wi,n in zip(w,names)})
    return out[1],out[2]
print('static ens',combo(['ease','ials','knn']))
print('time ens',combo(['tease','ials','trans']))
