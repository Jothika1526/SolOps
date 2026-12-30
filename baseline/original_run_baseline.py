"""Repeat the formerly selected 8-model baseline, using unchanged estimator configuration
and preprocessing. No tuning on test or development labels. All metrics from new labels."""
from baseline_models import *
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import cdist
import hashlib, platform, joblib, sklearn, scipy, catboost, xgboost

TARGETS=['Outlet Temperature','Thermal Efficiency']
ORDER=['GPR','FFNN','XGBoost','Random Forest','CatBoost','SVR','KNN','Kernel Ridge']
GPR_CONFIG=json.loads((Path(__file__).resolve().parent/'results/frozen_gpr_config.json').read_text())
FIXED={'KNN':dict(n_neighbors=9,p=2),'Kernel Ridge':dict(kernel='rbf',alpha=3.,gamma=None),'SVR':dict(C=.3,epsilon=.15,gamma='scale'),'Random Forest':dict(n_estimators=50,max_depth=1,min_samples_leaf=4,max_features=1.),'CatBoost':dict(iterations=50,depth=1,l2_leaf_reg=10.),'XGBoost':dict(n_estimators=50,max_depth=2,min_child_weight=2,reg_lambda=1.)}
def factory(name,target):
    mode='raw' if name=='FFNN' else 'physics'
    if name=='GPR':
        param=tuple(GPR_CONFIG[target]); return TunedGPR(param),param,param[0],True
    param=dict(hidden_layer_sizes=(8,) if target=='Outlet Temperature' else (4,),alpha=.3 if target=='Outlet Temperature' else 1.,activation='tanh') if name=='FFNN' else FIXED[name]
    return ScaledModel(models[name][0],param),param,mode,False

def maximin_order():
    assert len(D)==50 and D.index.is_unique and D[features+TARGETS].notna().all().all()
    assert np.isfinite(D[features+TARGETS].to_numpy()).all()
    assert not D[features].duplicated().any()
    _,holdout=train_test_split(D.index.to_numpy(),test_size=10,random_state=42)
    ids=[i for i in D.index if i not in holdout]; full=D[features].to_numpy()
    z=(D.loc[ids,features].to_numpy()-full.min(axis=0))/np.where(np.ptp(full,axis=0)==0,1,np.ptp(full,axis=0))
    dist=cdist(z,z); selected=[ids.index(24)]
    while len(selected)<len(ids):
        nearest=dist[:,selected].min(axis=1); nearest[selected]=-1; selected.append(int(nearest.argmax()))
    return [ids[i] for i in selected],holdout.tolist()

def fit_predict(name,target,x,y,xt):
    e,param,mode,raw=factory(name,target); z=x if raw else transform(x,mode); zt=xt if raw else transform(xt,mode)
    e.fit(z,y); return e,e.predict(z),e.predict(zt),param,mode,raw

def cv_predict(name,target,x,y,seed=42):
    oof=np.empty(len(y))
    for a,b in KFold(5,shuffle=True,random_state=seed).split(x):
        oof[b]=fit_predict(name,target,x[a],y[a],x[b])[2]
    return oof

def main():
    full_order,holdout=maximin_order()
    assert full_order[:25]==train and holdout==test and set(full_order[25:])==set(pool)
    out=ROOT/'results'; out.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
    new=ROOT/'data/FDM_X_Y_Results(2).xlsx'
    old=ROOT/'history/LHS_50_Maximin_WithTime (1).xlsx'
    olddf=pd.read_excel(old);olddf.columns=olddf.columns.str.strip().str.replace(r'\s+',' ',regex=True);olddf=olddf.set_index('S.NO')
    assert np.array_equal(D.loc[olddf.index,features].to_numpy(),olddf[features].to_numpy())
    audit={"source":new.name,"sha256":hashlib.sha256(new.read_bytes()).hexdigest(),"rows":len(D),"input_columns":features,"targets":TARGETS,"missing_cells":int(D.isna().sum().sum()),"duplicate_inputs":int(D[features].duplicated().sum()),"input_matches_previous_workbook":True,"outputs_changed":{t:int((D[t]!=olddf[t]).sum()) for t in TARGETS},"versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,"catboost":catboost.__version__,"xgboost":xgboost.__version__}}
    (out/'dataset_audit.json').write_text(json.dumps(audit,indent=2))
    for label,ids in [('initial_train',train),('fixed_test',test),('candidate_pool',pool)]:
        D.loc[ids,features if label=='candidate_pool' else D.columns].to_csv(ROOT/'data'/f'{label}.csv')
    pd.DataFrame([(i,label) for label,ids in [('initial_train',train),('fixed_test',test),('development_reserve',pool)] for i in ids],columns=['sample_id','role']).to_csv(ROOT/'data/split_manifest.csv',index=False)
    pd.DataFrame({'maximin_order':range(1,41),'sample_id':full_order}).to_csv(ROOT/'data/maximin_order.csv',index=False)
    rows=[]; preds=[]; configs={}
    for target in TARGETS:
        y=D.loc[train,target].to_numpy(); yt=D.loc[test,target].to_numpy()
        for name in ORDER:
            e,tr,te,param,mode,raw=fit_predict(name,target,X,y,Xt)
            oof=cv_predict(name,target,X,y)
            a,b,c=metrics(y,tr),metrics(yt,te),metrics(y,oof)
            rows.append(dict(target=target,model=name,train_r2=a[0],test_r2=b[0],cv_r2=c[0],train_rmse=a[1],train_mae=a[2],test_rmse=b[1],test_mae=b[2],cv_rmse=c[1],cv_mae=c[2],train_test_gap=a[0]-b[0],train_cv_gap=a[0]-c[0]))
            for part,ids,actual,pred in [('train',train,y,tr),('test',test,yt,te),('cv',train,y,oof)]:
                preds.extend(dict(target=target,model=name,split=part,sample_id=i,actual=v,predicted=w,residual=v-w) for i,v,w in zip(ids,actual,pred))
            slug=target.lower().replace(' ','_')
            if name=='GPR':
                _,std=e.predict(Xt,True); pd.DataFrame({'sample_id':test,'actual':yt,'predicted':te,'latent_std':std}).to_csv(out/f'gpr_uncertainty_{slug}.csv',index=False)
            configs[target+' / '+name]={'feature_mode':mode,'parameters':param,'fitted_estimator':str(e.g.kernel_) if raw else e.m.get_params()}
            path=ROOT/'models'/f'{slug}__{name.lower().replace(" ","_")}.joblib'
            joblib.dump({'estimator':e,'feature_mode':mode,'expects_raw':raw,'input_features':features,'target':target},path)
            loaded=joblib.load(path); np.testing.assert_allclose(loaded['estimator'].predict(Xt if raw else transform(Xt,mode)),te,rtol=1e-12,atol=1e-12)
            print(f'{target:20} {name:14} train {a[0]:.6f} test {b[0]:.6f} CV {c[0]:.6f}',flush=True)
    pd.DataFrame(rows).to_csv(out/'baseline_metrics.csv',index=False); pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False)
    (out/'final_model_parameters.json').write_text(json.dumps(configs,indent=2,default=str))
    print('Verified 16 saved estimators against live predictions; 25 train, 10 test and 15 reserve.',flush=True)

if __name__=='__main__':main()
