from neumf import *
import sys
for seed in [0]:
    p=run(tr,14,seed,log=False)
    s=np.asarray(pred(p,np.repeat(np.arange(NU)[:,None],100,1),test_c))
    r=ranks_full(s); print('neumf16 full HR %.4f NDCG %.4f'%met(r),'HR5 %.4f NDCG5 %.4f'%met(r,5)); np.save('r_neu.npy',r)
    d=te.sort_values('u').t.values-tr.groupby('u').t.max().values
    print('<=60',met(r[d<=60]),'>1h',met(r[d>3600]))
