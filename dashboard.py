"""Read-only Streamlit dashboard over pipeline artifacts."""
import json, os
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from retailiq.inventory import simulate,summarize

st.set_page_config(page_title='RetailIQ | Decision intelligence',layout='wide')
st.title('RetailIQ · Retail decision intelligence')
root=Path(os.environ.get('RETAILIQ_ARTIFACTS','artifacts'))
if not (root/'manifest.json').exists():
    st.info('Generate artifacts first: python -m retailiq.cli'); st.stop()
manifest=json.loads((root/'manifest.json').read_text())
st.caption(f"{manifest['source']} · {manifest['start']} to {manifest['end']} · {manifest['series']} series")
st.warning('Inventory levels, costs and lead times are simulated assumptions, not observed retailer records.')
@st.cache_data
def read(path, stamp):
    d=pd.read_csv(path)
    if 'date' in d: d['date']=pd.to_datetime(d.date)
    return d

def get(name):
    path=root/f'{name}.csv'; return read(str(path),path.stat().st_mtime_ns)
sales=get('sales'); store=st.sidebar.selectbox('Store',['All']+sorted(sales.store.unique().tolist())); available=sales if store=='All' else sales[sales.store==store]
sku=st.sidebar.selectbox('Product',['All']+sorted(available.sku.unique().tolist()))
def filt(d):
    if store!='All': d=d[d.store==store]
    if sku!='All': d=d[d.sku==sku]
    return d
s=filt(sales); f=filt(get('future_forecast')); t=filt(get('test_forecast')); inv=filt(get('inventory')); segments=filt(get('segments'))
a,b,c,d=st.columns(4); a.metric('Known-price revenue',f"${s.revenue.sum():,.0f}"); b.metric('Units sold',f'{s.units.sum():,.0f}'); c.metric('Next 28 days forecast',f'{f.forecast.sum():,.0f}'); denom=t.actual.sum(); d.metric('Holdout WAPE',f'{(t.actual-t.forecast).abs().sum()/denom:.1%}' if denom else 'N/A')
page=st.radio('View',['Overview','Forecasts','Inventory lab','Model evaluation','Data notes'],horizontal=True)
if page=='Overview':
    daily=s.groupby('date',as_index=False)[['units','revenue']].sum(); st.plotly_chart(px.line(daily,x='date',y='revenue',title='Daily known-price revenue'),use_container_width=True)
    st.plotly_chart(px.bar(s.groupby('category',as_index=False).revenue.sum(),x='category',y='revenue',title='Category revenue'),use_container_width=True)
    st.subheader('ABC–XYZ segmentation (global classification)'); st.dataframe(segments,use_container_width=True,hide_index=True)
elif page=='Forecasts':
    past=s.groupby('date').units.sum().tail(84); future=f.groupby('date').forecast.sum(); test=t.groupby('date')[['actual','forecast']].sum()
    fig=go.Figure([go.Scatter(x=past.index,y=past.values,name='Historical units'),go.Scatter(x=future.index,y=future.values,name='Future forecast',line=dict(dash='dash'))]); st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(px.line(test.reset_index(),x='date',y=['actual','forecast'],title='Unseen 28-day holdout'),use_container_width=True)
    st.caption('Residual bands are per series/day, not valid aggregate uncertainty intervals.'); st.dataframe(f,use_container_width=True,hide_index=True)
    st.download_button('Download filtered forecasts',f.to_csv(index=False),'forecasts.csv','text/csv')
elif page=='Inventory lab':
    st.subheader('Holdout policy comparison (simulated)'); agg=inv.groupby('model')[['demand','sold','lost','cost']].sum(); agg['fill_rate']=agg.sold/agg.demand.replace(0,float('nan')); st.dataframe(agg,use_container_width=True)
    st.subheader('What-if scenario — one selected series'); options=list(t[['store','sku']].drop_duplicates().itertuples(index=False,name=None)); pair=st.selectbox('Series',options); g=t[(t.store==pair[0])&(t.sku==pair[1])].sort_values('date')
    a,b,c=st.columns(3); initial=a.number_input('Opening stock',0,100000,100); lead=b.slider('Lead time (days)',1,14,3); safety=c.slider('Safety days',0,14,2); review=st.slider('Review interval',1,14,7); h=st.number_input('Holding cost / unit / day',0.,100.,.05); l=st.number_input('Lost sale cost / unit',0.,1000.,3.); o=st.number_input('Order cost',0.,1000.,5.)
    tr=simulate(g.actual,g.forecast,initial,lead,review,safety,h,l,o); r=summarize(tr); a,b,c=st.columns(3); a.metric('Fill rate',f"{r['fill_rate']:.1%}"); b.metric('Lost units',f"{r['lost']:,.0f}"); c.metric('Simulated cost',f"${r['cost']:,.2f}"); st.plotly_chart(px.line(tr,x='day',y=['ending_stock','lost','ordered'],title='Inventory trajectory'),use_container_width=True); st.dataframe(tr,hide_index=True)
elif page=='Model evaluation':
    st.caption('Global model selection: '+manifest['chosen_model']); scores=get('scores'); st.dataframe(scores,hide_index=True,use_container_width=True); st.plotly_chart(px.bar(scores[scores.split=='test'],x='model',y='mae',title='Final holdout MAE'),use_container_width=True); st.write('Empirical 80% interval coverage:',f"{manifest['test_coverage']:.1%}")
else:
    st.json(manifest); st.write('Price association is descriptive, not a causal elasticity estimate. Sales may understate demand during stockouts.')
