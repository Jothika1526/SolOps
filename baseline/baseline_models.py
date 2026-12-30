import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,pandas as pd,warnings,json,time
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold,GridSearchCV
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF,Matern
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
warnings.filterwarnings('ignore')
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
D=pd.read_excel(ROOT/'data'/'FDM_X_Y_Results(2).xlsx');D.columns=D.columns.str.strip().str.replace(r'\s+',' ',regex=True);D=D.set_index('S.NO')
train=[24,16,2,3,15,47,23,37,42,41,30,38,7,8,43,44,6,9,48,39,36,21,17,1,4];test=[14,40,31,46,18,49,27,26,33,20];pool=sorted(set(D.index)-set(train)-set(test));assert len(pool)==15
features=['VolumeFraction','HeatFlux','Height','Time','InletTemperature','AmbientTemperature','ConvectionCoefficient'];X=D.loc[train,features].to_numpy();Xt=D.loc[test,features].to_numpy()
models={
'GPR':(GaussianProcessRegressor(optimizer=None,random_state=42),[{'kernel':k,'alpha':a} for a in [.1,.03,.01,.003] for k in [RBF(4),RBF(2),Matern(3,nu=1.5),Matern(2,nu=2.5)]]),
'KNN':(KNeighborsRegressor(weights='uniform',n_jobs=1),[{'n_neighbors':k,'p':p} for k in [9,7,5,3] for p in [2,1]]),
'Kernel Ridge':(KernelRidge(),[{'kernel':'rbf','alpha':a,'gamma':g} for a in [1,.3,.1,.03,.01] for g in [.03,.1]]),
'SVR':(SVR(kernel='rbf'),[{'C':c,'epsilon':e,'gamma':g} for c in [.3,1,3,10] for e in [.15,.05] for g in ['scale',.05]]),
'Random Forest':(RandomForestRegressor(n_estimators=60,random_state=42,n_jobs=1),[{'max_depth':d,'min_samples_leaf':l,'max_features':1.} for l in [4,2] for d in [2,4]]),
'XGBoost':(XGBRegressor(objective='reg:squarederror',random_state=42,n_jobs=1,verbosity=0,learning_rate=.05,subsample=.9),[{'max_depth':d,'min_child_weight':w,'reg_lambda':r,'n_estimators':n} for d in [1,2,3] for w,r,n in [(3,10,100),(1,3,150)]]),
'CatBoost':(CatBoostRegressor(loss_function='RMSE',random_seed=42,verbose=False,thread_count=1,allow_writing_files=False,learning_rate=.05),[{'depth':d,'l2_leaf_reg':l,'iterations':n} for d in [2,3] for l,n in [(10,100),(5,150),(2,200)]]),
'FFNN':(MLPRegressor(solver='lbfgs',max_iter=600,random_state=42),[{'hidden_layer_sizes':h,'alpha':a,'activation':'tanh'} for a in [10.,3.,1.,.3] for h in [(4,),(8,)]])}
class ScaledModel:
 def __init__(self,m,params):
  self.m=clone(m).set_params(**params)
 def fit(self,X,y):
  self.sx=StandardScaler().fit(X);self.sy=StandardScaler().fit(y.reshape(-1,1));self.m.fit(self.sx.transform(X),self.sy.transform(y.reshape(-1,1)).ravel());return self
 def predict(self,X):return self.sy.inverse_transform(np.asarray(self.m.predict(self.sx.transform(X))).reshape(-1,1)).ravel()
def choose(name,X,y,seed):
 m,params=models[name];folds=list(KFold(4,shuffle=True,random_state=seed).split(X));errors=[]
 for param in params:
  errors.append([np.sqrt(mean_squared_error(y[b],ScaledModel(m,param).fit(X[a],y[a]).predict(X[b]))) for a,b in folds])
 errors=np.array(errors);mean=errors.mean(axis=1);b=mean.argmin();threshold=mean[b]+errors[b].std()/2
 chosen=np.flatnonzero(mean<=threshold)[0];return ScaledModel(m,params[chosen]).fit(X,y),params[chosen]
def metrics(y,p):return [r2_score(y,p),np.sqrt(mean_squared_error(y,p)),mean_absolute_error(y,p)]

from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct
def transform(x,mode):
 if mode=='raw':return x
 v,q,h,t,ti,ta,c=x.T
 heating=q*t/(h*997*4180);loss=c*(ti-ta)/q; lossheat=c*t/(h*997*4180)
 return np.column_stack([x,heating,loss,lossheat])
def kernel(kind,n):
 if kind=='fixed':return RBF(4, length_scale_bounds='fixed')
 l=np.full(n,3.) if 'ard' in kind else 3.
 radial=Matern(l,(.2,100),nu=2.5) if 'matern' in kind else RBF(l,(.2,100))
 k=ConstantKernel(1.,(.03,100))*radial
 if 'linear' in kind:k+=ConstantKernel(1.,(.01,100))*DotProduct(1.,(.01,10))
 return k
configs=[(mode,kind,a) for mode in ['raw','physics'] for kind in ['rbf_iso','matern_iso','rbf_ard','matern_ard','rbf_ard_linear','matern_iso_linear'] for a in [.001,.03]]+ [('raw','fixed',a) for a in [.003,.01,.03,.1]]
class TunedGPR:
 def __init__(self,c):self.c=c
 def fit(self,x,y):
  mode,kind,a=self.c;x=transform(x,mode);self.sx=StandardScaler().fit(x);self.sy=StandardScaler().fit(y[:,None]);self.g=GaussianProcessRegressor(kernel=kernel(kind,x.shape[1]),alpha=a,optimizer=None if kind=='fixed' else 'fmin_l_bfgs_b',random_state=42).fit(self.sx.transform(x),self.sy.transform(y[:,None]).ravel());return self
 def predict(self,x,return_std=False):
  z=self.g.predict(self.sx.transform(transform(x,self.c[0])),return_std=return_std)
  if return_std:return z[0]*self.sy.scale_[0]+self.sy.mean_[0],z[1]*self.sy.scale_[0]
  return z*self.sy.scale_[0]+self.sy.mean_[0]
