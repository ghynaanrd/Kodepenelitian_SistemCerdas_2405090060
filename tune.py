from models import *
import time,json
X=mat(fit); best={}
def ev(S): return met(ranks(S,val_c))
def keep(name,m,p,S):
    if name not in best or m[1]>best[name][0][1]: best[name]=(m,p); np.save(f'val_{name}.npy',S.astype(np.float32))
keep('pop',ev(pop(X)),{},pop(X))
for k in [50,100,200,400]:
    for sh in [0,50,200]:
        S=np.asarray(X@knn_B(X,k,sh)); keep('knn',ev(S),dict(k=k,shrink=sh),S)
print('knn',best['knn'],flush=True)
for lam in [50,100,200,300,500,800,1200,2000]:
    S=np.asarray(X@ease_B(X,lam)); keep('ease',ev(S),dict(lam=lam),S); print(lam,ev(S),flush=True)
for al in [0.6,0.8,1.0,1.2]:
    for be in [0.1,0.2,0.3,0.4]:
        for k in [100,300]:
            S=np.asarray(X@rp3_B(X,al,be,k)); keep('rp3',ev(S),dict(alpha=al,beta=be,k=k),S)
print('rp3',best['rp3'],flush=True)
json.dump({k:[list(map(float,v[0])),v[1]] for k,v in best.items()},open('best1.json','w'))
