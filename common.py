import numpy as np, pandas as pd, scipy.sparse as sp
D='ncf/Data/ml-1m.'
tr=pd.read_csv(D+'train.rating',sep='\t',names=['u','i','r','t'])
te=pd.read_csv(D+'test.rating',sep='\t',names=['u','i','r','t'])
neg=[list(map(int,l.split('\t')[1:])) for l in open(D+'test.negative')]
NU=6040; NI=3706
test_c=np.array([[te.i[u]]+neg[u] for u in range(NU)])   # kolom 0 = positif
# split validasi: interaksi terakhir tiap pengguna di data latih
tr['o']=np.arange(len(tr))
s=tr.sort_values(['u','t','o'])
vi=s.groupby('u').tail(1)
fit=tr.drop(vi.index)
val_pos=vi.sort_values('u').i.values
rng=np.random.default_rng(2024)
seen=[set(g) for _,g in tr.groupby('u').i]
val_c=np.empty((NU,101),int)
for u in range(NU):
    pool=np.setdiff1d(np.arange(NI),np.fromiter(seen[u]|{int(te.i[u])},int))
    val_c[u,0]=val_pos[u]; val_c[u,1:]=rng.choice(pool,100,replace=False)
def mat(df): return sp.csr_matrix((np.ones(len(df),np.float32),(df.u,df.i)),shape=(NU,NI))
def ranks(S,c):
    x=np.take_along_axis(S,c,1)
    return (x[:,1:]>x[:,:1]).sum(1)+0.5*(x[:,1:]==x[:,:1]).sum(1)
def met(r,k=10):
    h=r<k
    return h.mean(), np.where(h,1/np.log2(r+2),0).mean()
