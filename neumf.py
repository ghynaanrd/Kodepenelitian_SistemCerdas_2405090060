import sys,time,json,numpy as np,jax,jax.numpy as jnp
from common import *
K=int(sys.argv[1]) if len(sys.argv)>1 else 16; BS=1024; LR=1e-3
def init(seed):
    r=np.random.default_rng(seed); e=lambda n,d: jnp.array(r.normal(0,0.01,(n,d)),jnp.float32)
    lin=lambda i,o: (jnp.array(r.uniform(-1,1,(i,o))*np.sqrt(6/(i+o)),jnp.float32),jnp.zeros(o))
    return dict(pg=e(NU,K),qg=e(NI,K),pm=e(NU,2*K),qm=e(NI,2*K),l=[lin(4*K,4*K),lin(4*K,2*K),lin(2*K,K)],h=lin(2*K,1))
def f(p,u,i):
    x=jnp.concatenate([p['pm'][u],p['qm'][i]],-1)
    for W,b in p['l']: x=jax.nn.relu(x@W+b)
    z=jnp.concatenate([p['pg'][u]*p['qg'][i],x],-1); W,b=p['h']; return (z@W+b)[...,0]
def loss(p,u,i,y):
    o=f(p,u,i); return jnp.mean(jax.nn.softplus(o)-y*o)
@jax.jit
def epoch(state,U,I,Y):
    def step(s,b):
        p,m,v,t=s; t=t+1; g=jax.grad(loss)(p,*b)
        m=jax.tree.map(lambda m,g:.9*m+.1*g,m,g); v=jax.tree.map(lambda v,g:.999*v+.001*g*g,v,g)
        a=LR*jnp.sqrt(1-.999**t)/(1-.9**t)
        p=jax.tree.map(lambda p,m,v:p-a*m/(jnp.sqrt(v)+1e-8),p,m,v); return (p,m,v,t),None
    return jax.lax.scan(step,state,(U,I,Y))[0]
pred=jax.jit(f)
def evalc(p,c): return met(ranks_full(np.asarray(pred(p,np.repeat(np.arange(NU)[:,None],c.shape[1],1),c))))
def ranks_full(s): return (s[:,1:]>s[:,:1]).sum(1)+0.5*(s[:,1:]==s[:,:1]).sum(1)
def run(df,epochs,seed=0,log=True):
    rng=np.random.default_rng(seed); obs=mat(df).toarray()>0
    pu=df.u.values; pi=df.i.values; n=len(pu)
    p=init(seed); z=jax.tree.map(jnp.zeros_like,p); st=(p,z,z,0.0); hist=[]
    for ep in range(1,epochs+1):
        t0=time.time()
        nu=np.repeat(pu,4); ni=rng.integers(0,NI,len(nu))
        bad=obs[nu,ni]
        while bad.any(): ni[bad]=rng.integers(0,NI,bad.sum()); bad=obs[nu,ni]
        U=np.r_[pu,nu]; I=np.r_[pi,ni]; Y=np.r_[np.ones(n),np.zeros(len(nu))].astype(np.float32)
        perm=rng.permutation(len(U))[:len(U)//BS*BS]
        st=epoch(st,U[perm].reshape(-1,BS),I[perm].reshape(-1,BS),Y[perm].reshape(-1,BS))
        if log:
            v=evalc(st[0],val_c); t=evalc(st[0],test_c); hist.append([ep,float(v[0]),float(v[1]),float(t[0]),float(t[1])])
            print(ep,'val %.4f %.4f'%v,'test %.4f %.4f'%t,'%.0fs'%(time.time()-t0),flush=True)
            json.dump(hist,open(f'neumf_{K}.json','w'))
    return st[0]
if __name__=='__main__': run(fit,int(sys.argv[2]))
