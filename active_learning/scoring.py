"""Fixed-budget acquisition scoring, without FDM or model fitting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import sys,json,time,hashlib,platform
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'baseline'))
import baseline_models
from baseline_models import transform
from acquisition import expected_improvement, integrated_variance_reduction, METHODS
from candidate_generation import FEATURES,LOW,HIGH,lhs
import numpy as np
import pandas as pd
import joblib,scipy,sklearn
from scipy.linalg import solve_triangular
POOL_SIZE=10000; SEED=101
REF_SIZE=2048; REF_SEED=90817; AUDIT_REF_SIZE=4096; AUDIT_REF_SEED=90818
TARGETS={'temperature':'Outlet Temperature','efficiency':'Thermal Efficiency'}


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load_models(train):
    assert Path(baseline_models.__file__).resolve()==ROOT/'baseline_models.py'
    models={}
    for key,target in TARGETS.items():
        m=joblib.load(ROOT/'models'/f'{target.lower().replace(" ","_")}__gpr.joblib')['estimator']
        y=train[target].to_numpy(float); x=train[FEATURES].to_numpy(float)
        np.testing.assert_allclose(m.g.X_train_,m.sx.transform(transform(x,m.c[0])),atol=1e-12)
        np.testing.assert_allclose(m.g.y_train_,m.sy.transform(y[:,None]).ravel(),atol=1e-12)
        assert len(y)==25 and not m.g.normalize_y and np.ndim(m.g.alpha)==0
        models[key]=(m,float(y.max()),float(m.sy.scale_[0]))
    return models

def project(m,x):
    z=m.sx.transform(transform(x,m.c[0]))
    v=solve_triangular(m.g.L_,m.g.kernel_(m.g.X_train_,z),lower=True,check_finite=False)
    return z,v

def ivr(m,x,ref,chunk=256):
    """Posterior cross-covariance blocks in standardized units (no N x N matrix)."""
    zr,vr=project(m,ref); zx,vx=project(m,x)
    var=np.maximum(m.g.kernel_.diag(zx)-np.einsum('ij,ij->j',vx,vx),0)
    scores=np.empty(len(x))
    for lo in range(0,len(x),chunk):
        hi=min(lo+chunk,len(x))
        cross=m.g.kernel_(zr,zx[lo:hi])-vr.T@vx[:,lo:hi]
        scores[lo:hi]=integrated_variance_reduction(cross,var[lo:hi],float(m.g.alpha))
    return scores,var

def score(models,x,ref):
    data={}
    for t,(m,inc,scale) in models.items():
        mean,std=m.predict(x,return_std=True); val,var=ivr(m,x,ref)
        np.testing.assert_allclose(var,(std/scale)**2,atol=1e-9,rtol=1e-7)
        data[t+'_mean']=mean; data[t+'_std']=std
        data[t+'_EI']=expected_improvement(mean,std**2,inc)/scale
        data[t+'_MPV']=var; data[t+'_IVR']=val
    for method in METHODS:
        data[method]=.5*(data['temperature_'+method]+data['efficiency_'+method])
        assert np.isfinite(data[method]).all() and (data[method]>=0).all()
    return pd.DataFrame(data)

