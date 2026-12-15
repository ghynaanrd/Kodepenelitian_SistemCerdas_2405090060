from common import *
rk=np.load('ranks.npy',allow_pickle=True).item()
d=te.sort_values('u').t.values-tr.groupby('u').t.max().values
for nm,m in [('<=60s',d<=60),('60s-1h',(d>60)&(d<=3600)),('>1h',d>3600),('>1d',d>86400)]:
    print(nm,m.sum(),{n:[round(float(x),4) for x in met(rk[n][m])] for n in ['ease','ensA','ensB']})
