"""Train-only global-connectivity control and pooled logistic association primitives."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score as auc

C_GRID = (.0001,.001,.01,.1,1.)

def features(d, raw):
    a=np.abs(d)
    raw=raw.astype(np.float64)
    return np.column_stack((d.mean(1),d.std(1),a.mean(1),(a>2).mean(1),raw.mean(1),raw.std(1)))


def global_control(xtr,y,sites,xte):
    # Reproduce the original G1 program: one source-training scaler, 3 grouped inner splits.
    norm=StandardScaler().fit(xtr)
    x=norm.transform(xtr)
    groups=list(GroupKFold(3).split(x,groups=sites))
    def fit(c,xx,yy):
        return LogisticRegression(C=c,class_weight="balanced",max_iter=10000).fit(xx,yy)
    scores={}
    for c in C_GRID:
        vals=[]
        for tr,val in groups:
            pred=fit(c,x[tr],y[tr]).decision_function(x[val])
            vals.append(np.mean([auc(y[val][sites[val]==s],pred[sites[val]==s]) for s in np.unique(sites[val])]))
        scores[c]=np.mean(vals)
    c=max(C_GRID,key=lambda c:(round(scores[c],12),-c))
    return fit(c,x,y).decision_function(norm.transform(xte)),c


def nonlinear_parts(d, grid, phi, A):
    basis=np.stack([np.interp(d,grid,phi[:,k]) for k in range(A.shape[1])],axis=-1)
    by_edge=.5*np.einsum("nek,ek->ne",basis,A)
    return basis,by_edge


def auc_columns(y, columns):
    # Columns are different null draws; ranks give half credit to every tie.
    from scipy.stats import rankdata
    n1=int(y.sum())
    ranks=rankdata(columns,axis=0,method="average")
    return (ranks[y==1].sum(axis=0)-n1*(n1+1)/2)/(n1*(len(y)-n1))

def new_logistic(x,y):
    def nll(b):
        a=x@b
        return np.logaddexp(0,a).sum()-y@a
    def grad(b):
        return x.T@(expit(x@b)-y)
    sol=minimize(nll,np.zeros(x.shape[1]),jac=grad,method="BFGS",options={"gtol":1e-7,"maxiter":1000})
    assert np.max(np.abs(grad(sol.x)))<1e-4 and np.linalg.matrix_rank(x)==x.shape[1]
    pr=expit(x@sol.x)
    se=np.sqrt(np.diag(np.linalg.inv(x.T@((pr*(1-pr))[:,None]*x))))
    return -nll(sol.x),sol.x,se,pr
