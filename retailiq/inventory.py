"""Illustrative lost-sales inventory policy; assumptions are not historical facts."""
import numpy as np
import pandas as pd


def simulate(actual, forecast, initial_stock=100, lead_time=3, review_days=7, safety_days=2, holding_cost=.05, lost_sale_cost=3., order_cost=5.):
    actual=np.asarray(actual,float); forecast=np.asarray(forecast,float)
    if len(actual)!=len(forecast) or not len(actual) or not np.isfinite(actual).all() or not np.isfinite(forecast).all() or min(actual.min(),forecast.min(),initial_stock,holding_cost,lost_sale_cost,order_cost,safety_days)<0 or lead_time<1 or review_days<1:
        raise ValueError('Invalid inventory scenario')
    stock=float(initial_stock); pending={}; rows=[]
    for t,(a,f) in enumerate(zip(actual,forecast)):
        received=pending.pop(t,0.); stock+=received
        order=0.
        if t%review_days==0:
            # Near the horizon boundary, carry forward the final forecast.
            horizon=lead_time+review_days+safety_days
            demand=sum(forecast[min(j,len(forecast)-1)] for j in range(t,t+horizon))
            order=float(max(0,np.ceil(demand-stock-sum(pending.values()))))
            if order: pending[t+lead_time]=pending.get(t+lead_time,0.)+order
        sold=min(stock,a); lost=a-sold; stock-=sold
        rows.append(dict(day=t+1,demand=a,forecast=f,received=received,ordered=order,sold=sold,lost=lost,ending_stock=stock,on_order=sum(pending.values()),cost=stock*holding_cost+lost*lost_sale_cost+order_cost*(order>0)))
    return pd.DataFrame(rows)


def summarize(trace):
    demand=trace.demand.sum()
    return dict(demand=float(demand),sold=float(trace.sold.sum()),lost=float(trace.lost.sum()),fill_rate=float(trace.sold.sum()/demand) if demand else 1.,cost=float(trace.cost.sum()),average_stock=float(trace.ending_stock.mean()))


def abc_xyz(sales):
    d=sales.assign(revenue=sales.units*sales.price)
    g=d.groupby(['store','sku']).agg(revenue=('revenue','sum'),mean=('units','mean'),std=('units','std')).reset_index().sort_values('revenue',ascending=False)
    total=g.revenue.sum(); prior=(g.revenue.cumsum()-g.revenue)/total if total else np.ones(len(g))
    g['abc']=np.select([prior<.8,prior<.95],['A','B'],default='C')
    g['cv']=g['std'].fillna(0)/g['mean'].replace(0,np.nan)
    g['xyz']=np.select([g.cv<=.5,g.cv<=1],['X','Y'],default='Z')
    return g
