"""Refit all locked configurations to a *separate* reproduced/ directory.
Original constructors for RF, CatBoost and XGBoost are used unchanged.
No test-based hyperparameter search. The delivered saved models stay untouched.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd,joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from baseline_models import TunedGPR,transform,features,D
from knn_capacity import CapacityKNN
from original_run_baseline import factory
ROOT=Path(__file__).resolve().parent
MAN=json.loads((ROOT/'results/model_manifest.json').read_text())
def create(r):
 n,t,p=r['model'],r['target'],r['parameters']
 if r['source']=='Original uploaded ZIP':
  e,_,mode,raw=factory(n,t);return e,mode,raw
 if n=='KNN':return CapacityKNN(p),'raw',True
 if n=='GPR':return TunedGPR((p['mode'],p['kind'],p['alpha'])),'physics',True
 if n=='FFNN':m=MLPRegressor(solver='lbfgs',max_iter=600,random_state=42,activation='tanh',hidden_layer_sizes=tuple(p['hidden_layer_sizes']),alpha=p['alpha']);mode='raw'
 elif n=='SVR':m=SVR(kernel='rbf',**p);mode='physics'
 elif n=='Kernel Ridge':m=KernelRidge(kernel='rbf',**p);mode='physics'
 else:raise ValueError(n)
 e=TransformedTargetRegressor(regressor=Pipeline([('scale',StandardScaler()),('model',m)]),transformer=StandardScaler());return e,mode,mode=='raw'
def main():
 out=ROOT/'reproduced';(out/'models').mkdir(parents=True,exist_ok=True)
 tr=pd.read_csv(ROOT/'data/initial_train.csv',float_precision='round_trip');te=pd.read_csv(ROOT/'data/fixed_test.csv',float_precision='round_trip')
 x=tr[features].to_numpy();xt=te[features].to_numpy()
 rows=[]
 for r in MAN:
  t,n=r['target'],r['model'];orig=r['source']=='Original uploaded ZIP'
  if orig:
   aa=D.loc[tr['S.NO']];bb=D.loc[te['S.NO']];xx=aa[features].to_numpy();xxte=bb[features].to_numpy();y=aa[t].to_numpy();yt=bb[t].to_numpy()
  else:xx=x;xxte=xt;y=tr[t].to_numpy();yt=te[t].to_numpy()
  e,mode,raw=create(r);z=xx if raw else transform(xx,mode);zt=xxte if raw else transform(xxte,mode)
  e.fit(z,y);a=e.predict(z);b=e.predict(zt);oof=np.empty(len(y))
  for i,j in KFold(5,shuffle=True,random_state=42).split(z):oof[j]=create(r)[0].fit(z[i],y[i]).predict(z[j])
  row=dict(target=t,model=n)
  for s,ac,pr in [('train',y,a),('test',yt,b),('cv',y,oof)]:
   row[s+'_r2']=r2_score(ac,pr);row[s+'_rmse']=np.sqrt(mean_squared_error(ac,pr));row[s+'_mae']=mean_absolute_error(ac,pr)
  rows.append(row)
  joblib.dump(dict(estimator=e,feature_mode=mode,expects_raw=raw,input_features=features,target=t),out/r['model_file'])
  print(n,t,row['test_r2'],flush=True)
 now=pd.DataFrame(rows);now.to_csv(out/'metrics.csv',index=False)
 old=pd.read_csv(ROOT/'results/baseline_metrics.csv');keys=['target','model'];cols=[col for col in now.columns if col not in keys]
 old=old.set_index(keys).loc[now.set_index(keys).index,cols].to_numpy()
 np.testing.assert_allclose(now[cols].to_numpy(),old,rtol=1e-6,atol=1e-8)
 print('All frozen configurations reproduced within numerical tolerance. Original bundles were not changed.')
if __name__=='__main__':main()
