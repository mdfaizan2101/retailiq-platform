"""Direct multi-horizon forecasting; features never inspect beyond origin."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .data import KEY
from .advanced import croston_sba, extra_models

FEATURES=['horizon','lag0','lag1','lag6','lag13','lag27','mean7','mean28','std28','dow_sin','dow_cos','year_sin','year_cos']
HORIZON=28


def build_examples(data, origins, horizon=HORIZON, require_target=True):
    parts=[]
    for (store,sku),g in data.groupby(KEY,sort=False):
        g=g.sort_values('date').set_index('date'); y=g.units.to_numpy(float)
        for origin in origins:
            origin=pd.Timestamp(origin)
            idx=g.index.get_indexer([origin])[0]
            if idx<27 or (require_target and idx+horizon>=len(y)):
                continue
            past=y[idx-27:idx+1]
            hs=np.arange(1,horizon+1); dates=origin+pd.to_timedelta(hs,unit='D')
            f=pd.DataFrame({'store':store,'sku':sku,'origin':origin,'date':dates,'horizon':hs,
                'lag0':past[-1],'lag1':past[-2],'lag6':past[-7],'lag13':past[-14],'lag27':past[0],
                'mean7':past[-7:].mean(),'mean28':past.mean(),'std28':past.std(),
                'dow_sin':np.sin(2*np.pi*dates.dayofweek/7),'dow_cos':np.cos(2*np.pi*dates.dayofweek/7),
                'year_sin':np.sin(2*np.pi*dates.dayofyear/365.25),'year_cos':np.cos(2*np.pi*dates.dayofyear/365.25),
                'seasonal':past[-7:][(hs-1)%7], 'croston':croston_sba(past)})
            if require_target:
                f['actual']=y[idx+hs]
            parts.append(f)
    if not parts:
        raise ValueError('Insufficient history for forecasting')
    return pd.concat(parts,ignore_index=True)


def fit_models(train, advanced=False):
    x=train[FEATURES]; y=train.actual
    models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),
            'hist_gradient_boosting':HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=23,learning_rate=.09,l2_regularization=1,early_stopping=False,random_state=42)}
    if advanced: models.update(extra_models())
    with threadpool_limits(limits=2):
        for model in models.values(): model.fit(x,y)
    return models


def predict(models, examples):
    result={'seasonal_naive':examples.seasonal.to_numpy()}
    if 'lightgbm' in models: result['croston_sba']=examples.croston.to_numpy()
    with threadpool_limits(limits=2):
        result.update({k:np.maximum(0,m.predict(examples[FEATURES])) for k,m in models.items()})
    return result


def metrics(actual,pred):
    a=np.asarray(actual); p=np.asarray(pred); e=p-a; denom=np.abs(a).sum()
    return {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt(np.mean(e**2))),
            'wape':float(np.abs(e).sum()/denom) if denom else None,
            'bias_units':float(e.mean())}


def train_at(data, origin, stride=4, advanced=False):
    cutoff=pd.Timestamp(origin)
    historical=data[data.date<=cutoff]
    origins=pd.date_range(historical.date.min()+pd.Timedelta(days=27),cutoff-pd.Timedelta(days=HORIZON),freq=f'{stride}D')
    train=build_examples(historical,origins)
    assert train.date.max()<=cutoff
    return fit_models(train,advanced)


def forecast_at(data,origin,models,chosen,intervals=None,actual=False):
    examples=build_examples(data,[origin],require_target=actual)
    pred=predict(models,examples)[chosen]
    out=examples[['store','sku','origin','date','horizon']+(['actual'] if actual else [])].copy()
    out['forecast']=pred
    if intervals is not None:
        offsets=np.asarray([intervals[int(h)] for h in out.horizon])
        out['lower']=np.minimum(pred,np.maximum(0,pred+offsets[:,0])); out['upper']=np.maximum(pred,pred+offsets[:,1])
    return out
