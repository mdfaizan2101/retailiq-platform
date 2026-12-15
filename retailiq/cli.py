"""Train, evaluate and publish local dashboard artifacts."""
import argparse, json, sqlite3, hashlib, platform
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from .data import synthetic, load_m5
from .forecast import build_examples, train_at, predict, metrics, forecast_at
from .inventory import simulate, summarize, abc_xyz


def run(data, out, source, lead_time=3):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    end=data.date.max(); start=data.date.min()
    if (end-start).days<167: raise ValueError('At least 168 days required')
    origins=[end-pd.Timedelta(days=d) for d in [112,84,56,28]]
    rows=[]; residuals={}; forecasts={}
    for i,origin in enumerate(origins):
        models=train_at(data,origin)
        examples=build_examples(data,[origin]); preds=predict(models,examples)
        for name,p in preds.items():
            rows.append(dict(split='validation' if i<3 else 'test',origin=str(origin.date()),model=name,**metrics(examples.actual,p)))
            if i<3:
                r=pd.DataFrame({'horizon':examples.horizon,'residual':examples.actual-p}); residuals.setdefault(name,[]).append(r)
            else:
                f=examples[['store','sku','origin','date','horizon','actual']].copy(); f['forecast']=p; forecasts[name]=f
    scores=pd.DataFrame(rows); val=scores[scores.split=='validation']; chosen=val.groupby('model').mae.mean().idxmin()
    residual=pd.concat(residuals[chosen]); intervals={int(h):[float(v) for v in g.residual.quantile([.1,.9])] for h,g in residual.groupby('horizon')}
    test=forecasts[chosen].copy(); offsets=np.array([intervals[h] for h in test.horizon]); test['lower']=np.minimum(test.forecast,np.maximum(0,test.forecast+offsets[:,0])); test['upper']=np.maximum(test.forecast,test.forecast+offsets[:,1])
    test['covered']=(test.actual>=test.lower)&(test.actual<=test.upper)
    sim=[]; traces=[]
    for name in dict.fromkeys([chosen,'seasonal_naive']):
        for (store,sku),g in forecasts[name].groupby(['store','sku']):
            past=data[(data.store==store)&(data.sku==sku)&(data.date<=origins[-1])].tail(28)
            initial=float(np.ceil(past.units.mean()*7))
            tr=simulate(g.actual,g.forecast,initial_stock=initial,lead_time=lead_time)
            sim.append(dict(model=name,store=store,sku=sku,**summarize(tr))); traces.append(tr.assign(model=name,store=store,sku=sku))
    inventory=pd.DataFrame(sim); trace=pd.concat(traces,ignore_index=True)
    final_models=train_at(data,end); future=forecast_at(data,end,final_models,chosen,intervals)
    joblib.dump({'models':final_models,'chosen':chosen,'intervals':intervals,'origin':end},out/'models.joblib')
    historical=data.assign(revenue=data.units*data.price)
    segmentation=abc_xyz(data)
    known=historical[historical.price>0]; centered=known[['units','price']]-known.groupby(['store','sku'])[['units','price']].transform('mean')
    rho=spearmanr(centered.units,centered.price).statistic if len(known)>1 and centered.price.nunique()>1 and centered.units.nunique()>1 else np.nan
    files={'sales':historical,'scores':scores,'test_forecast':test,'future_forecast':future,'inventory':inventory,'inventory_trace':trace,'segments':segmentation}
    with sqlite3.connect(out/'retailiq.sqlite') as db:
        for name,frame in files.items():
            frame.to_csv(out/f'{name}.csv',index=False); frame.to_sql(name,db,if_exists='replace',index=False)
        db.execute('CREATE INDEX IF NOT EXISTS ix_sales_series_date ON sales(store,sku,date)')
    info=dict(source=source,rows=len(data),series=int(data.groupby(['store','sku']).ngroups),start=str(start.date()),end=str(end.date()),chosen_model=chosen,selection='mean validation MAE, 3 chronological non-overlapping 28-day folds',test_origin=str(origins[-1].date()),interval_nominal=.8,test_coverage=float(test.covered.mean()),price_coverage=float(len(known)/len(data)),price_sales_spearman=float(rho) if np.isfinite(rho) else None,inventory_assumptions=dict(lead_time=lead_time,review_days=7,safety_days=2,holding_cost=.05,lost_sale_cost=3.,order_cost=5.),data_sha256=hashlib.sha256(data.to_csv(index=False).encode()).hexdigest(),versions=dict(python=platform.python_version(),pandas=pd.__version__,sklearn=sklearn.__version__))
    (out/'manifest.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print(json.dumps(info,indent=2)); print(scores[scores.split=='test'].to_string(index=False))
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--m5-dir',type=Path); p.add_argument('--max-series',type=int,default=48); p.add_argument('--days',type=int); p.add_argument('--output',type=Path,default=Path('artifacts')); p.add_argument('--seed',type=int,default=42); p.add_argument('--stores',type=int,default=3); p.add_argument('--skus',type=int,default=8); p.add_argument('--lead-time',type=int,default=3)
    a=p.parse_args(); data=load_m5(a.m5_dir,a.max_series,a.days or 540) if a.m5_dir else synthetic(a.days or 420,a.stores,a.skus,a.seed)
    run(data,a.output,'M5 historical sales (bounded sample)' if a.m5_dir else 'Synthetic demo sales',a.lead_time)

if __name__=='__main__': main()
