from common import *
rk=np.load('ranks.npy',allow_pickle=True).item(); rk['neu']=np.load('r_neu.npy')
idx=np.random.default_rng(0).integers(0,NU,(5000,NU))
g=lambda r:(np.where(r<10,1.,0),np.where(r<10,1/np.log2(r+2),0))
for a,b in [('ensA','neu'),('ensA','ease'),('ensB','ensA')]:
    for nm,x,y in zip(['HR','NDCG'],g(rk[a]),g(rk[b])):
        d=x-y; print(a,b,nm,d.mean().round(4),np.percentile(d[idx].mean(1),[2.5,97.5]).round(4))
