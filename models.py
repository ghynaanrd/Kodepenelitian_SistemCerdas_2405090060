from common import *
def pop(X): return np.tile(np.asarray(X.sum(0)).ravel(),(NU,1))
def ease_B(X,lam):
    G=(X.T@X).toarray().astype(np.float64); G[np.diag_indices(NI)]+=lam
    P=np.linalg.inv(G); B=-P/np.diag(P); np.fill_diagonal(B,0); return B.astype(np.float32)
def knn_B(X,k,shrink):
    G=(X.T@X).toarray(); n=np.sqrt(np.diag(G)); S=G/(np.outer(n,n)+shrink+1e-9); np.fill_diagonal(S,0)
    th=-np.sort(-S,axis=0)[k-1]; S[S<th]=0; return S.astype(np.float32)
def rp3_B(X,alpha,beta,k):
    Xd=X.toarray()
    Pui=(Xd/np.maximum(Xd.sum(1,keepdims=True),1))**alpha
    Piu=(Xd.T/np.maximum(Xd.sum(0)[:,None],1))**alpha
    W=Piu@Pui
    W/=np.maximum(Xd.sum(0),1)**beta; np.fill_diagonal(W,0)
    th=-np.sort(-W,axis=1)[:,k-1:k]; W[W<th]=0
    W/=np.maximum(W.sum(1,keepdims=True),1e-12); return W.astype(np.float32)
def ials(X,d,alpha,reg,iters,seed=0,cb=None):
    rng=np.random.default_rng(seed)
    P=rng.normal(0,0.1/np.sqrt(d),(NU,d)); Q=rng.normal(0,0.1/np.sqrt(d),(NI,d))
    Xc=X.tocsr(); Xt=X.T.tocsr()
    def half(M,F):
        G=F.T@F; out=np.empty((M.shape[0],d))
        for u in range(M.shape[0]):
            idx=M.indices[M.indptr[u]:M.indptr[u+1]]
            if len(idx)==0: out[u]=0; continue
            Fi=F[idx]
            A=G+alpha*(Fi.T@Fi)+reg*np.eye(d)*(1+0.02*len(idx))
            out[u]=np.linalg.solve(A,(1+alpha)*Fi.sum(0))
        return out
    for it in range(iters):
        P=half(Xc,Q); Q=half(Xt,P)
        if cb: cb(it+1,P@Q.T)
    return (P@Q.T).astype(np.float32)
# matriks riwayat berbobot kebaruan (memakai timestamp)
def hist(df,a,tau):
    s=df.sort_values(['u','t','o'])
    k=s.groupby('u').cumcount(ascending=False).values
    w=(a+(1-a)*np.exp(-k/tau)).astype(np.float32)
    return sp.csr_matrix((w,(s.u.values,s.i.values)),shape=(NU,NI))
def trans(df,win,beta,decay=0.7):
    s=df.sort_values(['u','t','o']); C=np.zeros((NI,NI))
    u=s.u.values; i=s.i.values
    for k in range(1,win+1):
        m=u[k:]==u[:-k]; np.add.at(C,(i[:-k][m],i[k:][m]),decay**(k-1))
    n=np.bincount(i,minlength=NI)+1.0
    return (C/(C.sum(1,keepdims=True)+10)/(n[None,:]/n.mean())**beta).astype(np.float32)
def zs(S,c):
    x=np.take_along_axis(S,c,1); return (x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-9)
