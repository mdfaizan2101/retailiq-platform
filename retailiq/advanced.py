"""Optional advanced models, explainability, statistical analysis and tracking."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from .inventory import simulate, summarize


def croston_sba(values, alpha=.15):
    """Bias-adjusted Croston estimate, with observed zero periods included."""
    y=np.asarray(values,float); idx=np.flatnonzero(y>0)
    if not len(idx): return 0.
    size=y[idx[0]]; interval=idx[0]+1.
    for a,b in zip(idx[:-1],idx[1:]):
        size+=alpha*(y[b]-size); interval+=alpha*(b-a-interval)
    return float((1-alpha/2)*size/interval)


def extra_models():
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    return {
        'lightgbm':LGBMRegressor(n_estimators=100,num_leaves=23,learning_rate=.07,n_jobs=2,verbosity=-1,random_state=42),
        'xgboost':XGBRegressor(n_estimators=100,max_depth=5,learning_rate=.07,n_jobs=2,tree_method='hist',random_state=42),
    }


def explanations(model, x, features, limit=150):
    """SHAP values explain raw model outputs before nonnegative clipping."""
    import shap
    from sklearn.pipeline import Pipeline
    sample=x[features].sample(min(limit,len(x)),random_state=42)
    if isinstance(model,Pipeline):
        z=model[:-1].transform(sample)
        exp=shap.LinearExplainer(model[-1],z)(z)
    else:
        exp=shap.TreeExplainer(model)(sample)
    vals=np.asarray(exp.values)
    base=np.broadcast_to(np.asarray(exp.base_values).reshape(-1), (len(sample),))
    raw=model.predict(sample)
    if not np.allclose(base+vals.sum(axis=1),raw,atol=1e-3,rtol=1e-4):
        raise ValueError('SHAP additivity check failed')
    return pd.DataFrame({'feature':features,'mean_abs_shap':np.abs(vals).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False)


def stats_summary(data):
    """Paired exploratory comparison of weekend and weekday mean sales by series."""
    x=data.assign(weekend=data.date.dt.dayofweek>=5)
    pairs=x.groupby(['store','sku','weekend']).units.mean().unstack()
    diff=(pairs[True]-pairs[False]).dropna().to_numpy()
    rng=np.random.default_rng(42)
    boot=rng.choice(diff,size=(1000,len(diff)),replace=True).mean(axis=1)
    p=float(wilcoxon(diff).pvalue) if np.any(diff) else 1.
    return {'paired_series':len(diff),'weekend_minus_weekday':float(diff.mean()),'bootstrap_low':float(np.quantile(boot,.025)),'bootstrap_high':float(np.quantile(boot,.975)),'wilcoxon_p':p,'caveat':'Exploratory paired series analysis; shared store/product effects violate strict independence. Not causal.'}


def policy_eval(folds, lead_time, review, safety):
    sums={'demand':0.,'sold':0.,'cost':0.}
    for actual,forecast,initial in folds:
        s=summarize(simulate(actual,forecast,initial,lead_time,review,safety))
        for k in sums: sums[k]+=s[k]
    sums['fill_rate']=sums['sold']/sums['demand'] if sums['demand'] else 1.
    return sums


def select_policy(folds, lead_time=3, target=.99):
    """Discrete cost minimization subject to validation fill-rate constraint."""
    if not folds or not 0<=target<=1: raise ValueError('Invalid policy inputs')
    rows=[]
    for review in (3,7,14):
        for safety in (0,1,2,3,5,7,10):
            rows.append(dict(review_days=review,safety_days=safety,**policy_eval(folds,lead_time,review,safety)))
    grid=pd.DataFrame(rows); grid['feasible']=grid.fill_rate>=target
    feasible=grid[grid.feasible]
    best=(feasible.sort_values(['cost','fill_rate'],ascending=[True,False]) if len(feasible) else grid.sort_values(['fill_rate','cost'],ascending=[False,True])).iloc[0]
    return grid, {'review_days':int(best.review_days),'safety_days':int(best.safety_days),'validation_fill_rate':float(best.fill_rate),'validation_cost':float(best.cost),'target':target,'feasible':bool(best.feasible)}


def track_run(uri, info, scores, out):
    """Record one reproducible run to caller-selected MLflow tracking storage."""
    import mlflow
    mlflow.set_tracking_uri(uri); mlflow.set_experiment('retailiq')
    with mlflow.start_run() as run:
        mlflow.log_params({'source':info['source'],'data_sha256':info['data_sha256'],'selected_model':info['chosen_model'],'rows':info['rows'],'series':info['series']})
        for row in scores.itertuples():
            if row.split=='test':
                for metric in ('mae','rmse','wape'):
                    v=getattr(row,metric)
                    if pd.notna(v): mlflow.log_metric(f'{row.model}_{metric}',float(v))
        for name in ('manifest.json','scores.csv','policy_grid.csv','shap.csv','models.joblib','statistics.json'):
            mlflow.log_artifact(str(out/name))
        return run.info.run_id
