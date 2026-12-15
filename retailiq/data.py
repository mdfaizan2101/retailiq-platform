"""Deterministic synthetic sales and a bounded official M5 CSV adapter."""
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ["store", "sku"]
COLS = ["date", *KEY, "category", "units", "price"]


def synthetic(days=420, stores=3, skus=8, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    frames = []
    for s in range(stores):
        for k in range(skus):
            base = 5 + k * 3 + s * 2
            t = np.arange(days)
            price = (3 + k * 1.4) * np.where((t // 7 + k) % 9 == 0, .85, 1.)
            rate = base * (1 + .20 * np.sin(2*np.pi*t/7) + .15*np.sin(2*np.pi*t/90))
            rate *= (1 + .0007*t) * np.where(price < 3+k*1.4, 1.22, 1.)
            units = rng.poisson(np.maximum(rate, .1))
            frames.append(pd.DataFrame(dict(date=dates, store=f"S{s+1:02}", sku=f"SKU{k+1:03}", category=["Food", "Home", "Hobby"][k%3], units=units, price=price)))
    return validate(pd.concat(frames, ignore_index=True))


def validate(df):
    missing = set(COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    d = df[COLS].copy()
    d['date'] = pd.to_datetime(d.date, errors='raise')
    if d.empty or d.isna().any().any() or d.duplicated(KEY+['date']).any():
        raise ValueError('Empty, null or duplicate sales records')
    for c in ['units','price']:
        d[c] = pd.to_numeric(d[c], errors='raise')
        if not np.isfinite(d[c]).all() or (d[c]<0).any():
            raise ValueError(f'Invalid {c}')
    if (d.units % 1 != 0).any():
        raise ValueError('Units must be integer counts')
    for _, g in d.groupby(KEY):
        if len(g) != (g.date.max()-g.date.min()).days+1 or g.category.nunique()!=1:
            raise ValueError('Each series must be daily and have a stable category')
        if g.date.min()!=d.date.min() or g.date.max()!=d.date.max():
            raise ValueError('Series must share a common date range')
    return d.sort_values(KEY+['date']).reset_index(drop=True)


def load_m5(root, max_series=48, days=540):
    """Read official files locally; sample deterministically before melting.

    Missing historical prices use a zero sentinel; revenue excludes those
    observations and is reported as known-price revenue. Forecasting
    deliberately does not use price, avoiding unavailable future prices.
    """
    root=Path(root)
    if max_series<1 or days<1:
        raise ValueError('Positive series and days required')
    path=root/'sales_train_evaluation.csv'
    if not path.exists():
        path=root/'sales_train_validation.csv'
    sales=pd.read_csv(path,nrows=max_series)
    cols=sorted([c for c in sales if c.startswith('d_')], key=lambda x:int(x[2:]))[-days:]
    ids=['item_id','store_id','cat_id']
    long=sales[ids+cols].melt(ids,var_name='d',value_name='units')
    cal=pd.read_csv(root/'calendar.csv',usecols=['d','date','wm_yr_wk'])
    prices=pd.read_csv(root/'sell_prices.csv',usecols=['store_id','item_id','wm_yr_wk','sell_price'])
    long=long.merge(cal,on='d',validate='many_to_one').merge(prices,on=['store_id','item_id','wm_yr_wk'],how='left',validate='many_to_one')
    long=long.rename(columns={'store_id':'store','item_id':'sku','cat_id':'category','sell_price':'price'}).sort_values(['store','sku','date'])
    # Do not silently impute prices for revenue; unknown observations are excluded via zero sentinel.
    long['price']=long.price.fillna(0)
    return validate(long)
