"""Advanced benchmark, held-out policy evaluation, SHAP and experiment tracking."""
import argparse, hashlib, json, sqlite3, platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from .data import synthetic, load_m5, validate
from .forecast import build_examples, train_at, predict, metrics, forecast_at, FEATURES
from .inventory import simulate, summarize, abc_xyz
from .advanced import explanations, stats_summary, select_policy, track_run


def cases(data, frame, origin):
    for (store,sku),g in frame.groupby(['store','sku']):
        past=data[(data.store==store)&(data.sku==sku)&(data.date<=origin)].tail(28)
        yield store,sku,g.sort_values('horizon'),float(np.ceil(past.units.mean()*7))


def run(data,out,source,lead_time=3,target=.99,tracking_uri=None):
    data=validate(data); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    end=data.date.max(); start=data.date.min()
    if (end-start).days<195: raise ValueError('At least 196 days required for 5 folds')
    origins=[end-pd.Timedelta(days=d) for d in (140,112,84,56,28)]
    rows=[]; predictions={}; model_at_test=None
    for i,origin in enumerate(origins):
        models=train_at(data,origin,advanced=True); examples=build_examples(data,[origin]); preds=predict(models,examples)
        split='validation' if i<3 else ('calibration' if i==3 else 'test')
        for name,p in preds.items():
            rows.append(dict(split=split,origin=str(origin.date()),model=name,**metrics(examples.actual,p)))
            f=examples[['store','sku','origin','date','horizon','actual']].copy(); f['forecast']=p; predictions[i,name]=f
        if i==4: model_at_test=models
    scores=pd.DataFrame(rows); chosen=scores[scores.split=='validation'].groupby('model').mae.mean().idxmin()
    cal=predictions[3,chosen].copy(); cal['residual']=cal.actual-cal.forecast
    intervals={int(h):[float(v) for v in g.residual.quantile([.1,.9])] for h,g in cal.groupby('horizon')}
    test=predictions[4,chosen].copy(); offsets=np.array([intervals[h] for h in test.horizon]); test['lower']=np.minimum(test.forecast,np.maximum(0,test.forecast+offsets[:,0])); test['upper']=np.maximum(test.forecast,test.forecast+offsets[:,1]); test['covered']=(test.actual>=test.lower)&(test.actual<=test.upper)
    folds=[(g.actual,g.forecast,initial) for i in range(3) for _,_,g,initial in cases(data,predictions[i,chosen],origins[i])]
    grid,policy=select_policy(folds,lead_time,target)
    sim=[]; traces=[]
    for label,name,review,safety in [('baseline','seasonal_naive',7,2),('selected_fixed',chosen,7,2),('selected_optimized',chosen,policy['review_days'],policy['safety_days'])]:
        for store,sku,g,initial in cases(data,predictions[4,name],origins[4]):
            tr=simulate(g.actual,g.forecast,initial,lead_time,review,safety)
            sim.append(dict(model=label,store=store,sku=sku,**summarize(tr))); traces.append(tr.assign(model=label,store=store,sku=sku))
    # Explain the exact holdout model, not a model refitted on test outcomes.
    explained=chosen if chosen in model_at_test else 'lightgbm'
    importance=explanations(model_at_test[explained],build_examples(data,[origins[4]]),FEATURES)
    final_models=train_at(data,end,advanced=True); future=forecast_at(data,end,final_models,chosen,intervals)
    joblib.dump({'models':final_models,'chosen':chosen,'intervals':intervals,'origin':end},out/'models.joblib')
    sales=data.assign(revenue=data.units*data.price)
    files={'sales':sales,'scores':scores,'test_forecast':test,'future_forecast':future,'inventory':pd.DataFrame(sim),'inventory_trace':pd.concat(traces,ignore_index=True),'segments':abc_xyz(data),'policy_grid':grid,'shap':importance}
    with sqlite3.connect(out/'retailiq.sqlite') as db:
        for name,frame in files.items():
            frame.to_csv(out/f'{name}.csv',index=False); frame.to_sql(name,db,if_exists='replace',index=False)
        db.execute('CREATE INDEX IF NOT EXISTS ix_sales_series_date ON sales(store,sku,date)')
    (out/'statistics.json').write_text(json.dumps(stats_summary(data),indent=2))
    info=dict(version='1.0.0',source=source,rows=len(data),series=data.groupby(['store','sku']).ngroups,start=str(start.date()),end=str(end.date()),chosen_model=chosen,selection='3 chronological validation folds; separate calibration and final test',test_origin=str(origins[4].date()),interval_nominal=.8,test_coverage=float(test.covered.mean()),price_coverage=float((data.price>0).mean()),policy=policy,shap_model=explained,inventory_assumptions=dict(lead_time=lead_time,holding_cost=.05,lost_sale_cost=3.,order_cost=5.),data_sha256=hashlib.sha256(data.to_csv(index=False).encode()).hexdigest(),versions=dict(python=platform.python_version(),pandas=pd.__version__,sklearn=sklearn.__version__))
    (out/'manifest.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    if tracking_uri:
        info['mlflow_run_id']=track_run(tracking_uri,info,scores,out)
        (out/'manifest.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print(json.dumps(info,indent=2)); print(scores[scores.split=='test'].to_string(index=False)); return info


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--m5-dir',type=Path); p.add_argument('--max-series',type=int,default=48); p.add_argument('--days',type=int); p.add_argument('--stores',type=int,default=3); p.add_argument('--skus',type=int,default=8); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path,default=Path('artifacts')); p.add_argument('--lead-time',type=int,default=3); p.add_argument('--target',type=float,default=.99); p.add_argument('--tracking-uri'); a=p.parse_args()
    data=load_m5(a.m5_dir,a.max_series,a.days or 540) if a.m5_dir else synthetic(a.days or 420,a.stores,a.skus,a.seed)
    run(data,a.output,'M5 historical sales (bounded sample)' if a.m5_dir else 'Synthetic demo sales',a.lead_time,a.target,a.tracking_uri)

if __name__=='__main__': main()
