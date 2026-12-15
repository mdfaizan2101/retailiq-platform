import numpy as np
import pandas as pd
import pytest
from retailiq.data import synthetic,validate,load_m5
from retailiq.forecast import build_examples,metrics,train_at,forecast_at
from retailiq.inventory import simulate,summarize,abc_xyz


def test_synthetic_reproducible():
    a=synthetic(60,1,2); pd.testing.assert_frame_equal(a,synthetic(60,1,2)); assert len(a)==120

@pytest.mark.parametrize('kind',['duplicate','negative','missing_day','fraction','nan'])
def test_bad_data(kind):
    d=synthetic(60,1,1)
    if kind=='duplicate': d=pd.concat([d,d.iloc[:1]])
    elif kind=='negative': d.loc[0,'units']=-1
    elif kind=='missing_day': d=d.drop(5)
    elif kind=='fraction': d['units']=d.units.astype(float); d.loc[0,'units']=.5
    else: d.loc[0,'price']=np.nan
    with pytest.raises(ValueError): validate(d)


def test_no_future_feature_leakage():
    d=synthetic(90,1,2); origin=d.date.min()+pd.Timedelta(days=40)
    a=build_examples(d,[origin]); mutated=d.copy(); mutated.loc[mutated.date>origin,'units']+=10000
    b=build_examples(mutated,[origin]); pd.testing.assert_frame_equal(a.drop(columns='actual'),b.drop(columns='actual')); assert not a.actual.equals(b.actual)


def test_naive_and_metrics():
    d=synthetic(90,1,1); origin=d.date.iloc[40]; a=build_examples(d,[origin]); np.testing.assert_array_equal(a.seasonal.iloc[:7],d.units.iloc[34:41]); assert metrics([0,0],[0,1])['wape'] is None; assert metrics([1,3],[2,2])['wape']==.5


def test_future_prediction():
    d=synthetic(100,1,2); origin=d.date.max(); model=train_at(d,origin); f=forecast_at(d,origin,model,'ridge'); assert len(f)==56; assert f.date.min()>origin; assert (f.forecast>=0).all()


def test_inventory_conservation_and_lead():
    tr=simulate([10]*14,[10]*14,0,3,7,2); assert tr.received.iloc[:3].sum()==0; assert tr.received.iloc[3]>0; assert (tr.ending_stock>=0).all(); assert tr.sold.sum()+tr.lost.sum()==tr.demand.sum(); assert tr.received.sum()-tr.sold.sum()==tr.ending_stock.iloc[-1]; assert 0<=summarize(tr)['fill_rate']<=1


def test_inventory_invalid():
    with pytest.raises(ValueError): simulate([1],[-2])


def test_abc_xyz():
    a=abc_xyz(synthetic(60,1,3)); assert len(a)==3; assert set(a.abc)<=set('ABC'); assert set(a.xyz)<=set('XYZ')


def test_m5_adapter(tmp_path):
    pd.DataFrame({'item_id':['i'],'store_id':['s'],'cat_id':['c'],'d_1':[1],'d_2':[2]}).to_csv(tmp_path/'sales_train_evaluation.csv',index=False)
    pd.DataFrame({'d':['d_1','d_2'],'date':['2020-01-01','2020-01-02'],'wm_yr_wk':[1,1]}).to_csv(tmp_path/'calendar.csv',index=False)
    pd.DataFrame({'item_id':['i'],'store_id':['s'],'wm_yr_wk':[1],'sell_price':[2.5]}).to_csv(tmp_path/'sell_prices.csv',index=False)
    a=load_m5(tmp_path); assert a.units.tolist()==[1,2]; assert a.price.tolist()==[2.5,2.5]
