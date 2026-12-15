from models import *
import json
best=json.load(open('best1.json')); P={k:v[1] for k,v in best.items()}; print(P)
X=mat(tr); S={}
S['pop']=pop(X).astype(np.float32)
S['knn']=np.asarray(X@knn_B(X,P['knn']['k'],P['knn']['shrink']))
S['rp3']=np.asarray(X@rp3_B(X,P['rp3']['alpha'],P['rp3']['beta'],P['rp3']['k']))
S['ease']=np.asarray(X@ease_B(X,P['ease']['lam']))
p=P['ials']; S['ials']=ials(X,p['d'],p['alpha'],p['reg'],p['iters'])
p=P['tease']; S['tease']=np.asarray(hist(tr,p['a'],p['tau'])@ease_B(X,p['lam']))
p=P['trans']; S['trans']=np.asarray(hist(tr,0,p['tau'])@trans(tr,p['win'],p['beta']))
def combo_s(w,c): return sum(v*zs(S[n],c) for n,v in w.items())
def R(x): return (x[:,1:]>x[:,:1]).sum(1)+0.5*(x[:,1:]==x[:,:1]).sum(1)
W={'ensA':{'ease':.6,'ials':.4},'ensB':{'tease':.3,'ials':.2,'trans':.5}}
rk={n:ranks(S[n],test_c) for n in S}
for n,w in W.items(): rk[n]=R(combo_s(w,test_c))
for n,r in rk.items(): print(n,'HR %.4f NDCG %.4f'%met(r),'HR5 %.4f NDCG5 %.4f'%met(r,5))
np.save('ranks.npy',rk,allow_pickle=True)
# seed iALS
for seed in [1,2]:
    S0=S['ials']; S['ials']=ials(X,P['ials']['d'],P['ials']['alpha'],P['ials']['reg'],P['ials']['iters'],seed=seed)
    for n,w in W.items(): print('seed',seed,n,met(R(combo_s(w,test_c))))
    S['ials']=S0
# bootstrap
rng=np.random.default_rng(0); idx=rng.integers(0,NU,(5000,NU))
for n in ['ease','ensA','ensB']:
    r=rk[n]; h=(r<10).astype(float); g=np.where(r<10,1/np.log2(r+2),0)
    for nm,v,ref in [('HR',h,.730),('NDCG',g,.447)]:
        b=v[idx].mean(1); print('CI',n,nm,np.percentile(b,[2.5,97.5]).round(4),ref)
# full ranking
allc=np.arange(NI); mask=X.toarray()>0
full={'pop':S['pop'],'ease':S['ease']}
for n,w in W.items():
    full[n]=sum(v*((S[k]-S[k].mean(1,keepdims=True))/(S[k].std(1,keepdims=True)+1e-9)) for k,v in w.items())
for n,M in full.items():
    M=np.where(mask,-1e30,M); t=M[np.arange(NU),te.i.values][:,None]; r=(M>t).sum(1)
    top=np.argpartition(-M,10,axis=1)[:,:10]
    print('full',n,met(r),'coverage',len(np.unique(top))/NI)
# statistik waktu
last=tr.groupby('u').t.max().values; d=te.sort_values('u').t.values-last
print('same ts',(d==0).mean(),'within 60s',(d<=60).mean(),'within 1h',(d<=3600).mean(),'neg',(d<0).mean())
