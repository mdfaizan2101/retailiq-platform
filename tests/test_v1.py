import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from retailiq.advanced import croston_sba, select_policy, explanations, stats_summary
from retailiq.data import synthetic
from retailiq.forecast import train_at, build_examples, FEATURES


def test_croston():
    assert croston_sba([0,0,0])==0
    assert 0<croston_sba([0,4,0,0,4,0])<4


def test_policy_grid_and_infeasibility():
    grid,p=select_policy([(np.ones(28)*10,np.ones(28)*10,100)],target=.99)
    assert len(grid)==21 and p['feasible']
    assert p['validation_cost']==grid[grid.feasible].cost.min()
    _,p=select_policy([(np.ones(28)*10,np.zeros(28),0)],target=.99)
    assert not p['feasible']


def test_stats():
    s=stats_summary(synthetic(90,2,2)); assert s['paired_series']==4
    assert 0<=s['wilcoxon_p']<=1 and s['bootstrap_low']<=s['bootstrap_high']


def test_advanced_explainers():
    pytest.importorskip('shap'); pytest.importorskip('lightgbm'); pytest.importorskip('xgboost')
    d=synthetic(100,1,2); origin=d.date.iloc[70]; models=train_at(d,origin,advanced=True); x=build_examples(d,[origin])
    for name in ('ridge','hist_gradient_boosting','lightgbm','xgboost'):
        result=explanations(models[name],x,FEATURES,limit=20); assert len(result)==len(FEATURES) and (result.mean_abs_shap>=0).all()


@pytest.fixture(scope='module')
def v1_artifacts(tmp_path_factory):
    pytest.importorskip('shap'); pytest.importorskip('lightgbm'); pytest.importorskip('xgboost')
    from retailiq.v1 import run
    p=tmp_path_factory.mktemp('v1'); info=run(synthetic(224,1,3),p,'Synthetic v1 fixture'); return p,info


def test_v1_pipeline(v1_artifacts):
    p,info=v1_artifacts; scores=pd.read_csv(p/'scores.csv')
    assert len(scores)==30 and set(scores.split)=={'validation','calibration','test'}
    assert info['chosen_model']==scores[scores.split=='validation'].groupby('model').mae.mean().idxmin()
    assert len(pd.read_csv(p/'policy_grid.csv'))==21
    assert set(pd.read_csv(p/'inventory.csv').model)=={'baseline','selected_fixed','selected_optimized'}
    assert json.loads((p/'manifest.json').read_text())['version']=='1.0.0'


def test_mlflow(v1_artifacts,tmp_path):
    mlflow=pytest.importorskip('mlflow')
    from retailiq.advanced import track_run
    p,info=v1_artifacts; uri='sqlite:///'+str(tmp_path/'tracking.db')
    run_id=track_run(uri,info,pd.read_csv(p/'scores.csv'),p)
    client=mlflow.tracking.MlflowClient(tracking_uri=uri)
    assert client.get_run(run_id).data.params['selected_model']==info['chosen_model']
    assert 'models.joblib' in {x.path for x in client.list_artifacts(run_id)}


def test_dashboard(v1_artifacts,monkeypatch):
    pytest.importorskip('streamlit'); pytest.importorskip('plotly')
    from streamlit.testing.v1 import AppTest
    p,_=v1_artifacts; monkeypatch.setenv('RETAILIQ_ARTIFACTS',str(p))
    dashboard_path=Path(__file__).resolve().parents[1] / 'dashboard.py'
    app=AppTest.from_file(str(dashboard_path),default_timeout=30).run()
    assert not app.exception
    for page in ('Forecasts','Inventory lab','Model evaluation','Explainability','Policy optimization','Statistics','Data notes'):
        app.radio[0].set_value(page).run(); assert not app.exception
