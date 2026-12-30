"""Input-only physics-aware, capacity-limited KNN, locked after training CV."""
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.neighbors import KNeighborsRegressor

def feature_array(x):
    x=np.asarray(x,dtype=float)
    v,q,h,t,ti,ta,c=x.T
    heating=q*t/(h*997*4180)
    loss=c*(ti-ta)/q
    lossheat=c*t/(h*997*4180)
    return np.column_stack([x,heating,loss,lossheat,ti-ta,c/q])

class CapacityKNN:
    """Accept all seven raw inputs; choose locked columns internally."""
    def __init__(self, params):
        self.params=params
    def design(self,x):
        z=self.scaler_.transform(feature_array(x)[:,self.params['cols']])
        z[:,0]*=self.params['first_feature_weight']
        return z
    def fit(self,x,y):
        p=self.params
        self.scaler_={'standard':StandardScaler,'robust':RobustScaler,'minmax':MinMaxScaler}[p['scaler']]().fit(feature_array(x)[:,p['cols']])
        self.model_=KNeighborsRegressor(n_neighbors=p['k'],p=p['p'],weights='uniform',algorithm='brute',n_jobs=1).fit(self.design(x),y)
        return self
    def predict(self,x):
        return self.model_.predict(self.design(x))
