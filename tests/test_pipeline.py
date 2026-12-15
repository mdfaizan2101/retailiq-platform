import json
import sqlite3
import pandas as pd
from retailiq.cli import run
from retailiq.data import synthetic


def test_end_to_end(tmp_path):
    info=run(synthetic(180,1,2),tmp_path,'Synthetic test fixture')
    assert info['rows']==360 and 0<=info['test_coverage']<=1
    future=pd.read_csv(tmp_path/'future_forecast.csv'); test=pd.read_csv(tmp_path/'test_forecast.csv')
    assert len(future)==len(test)==56
    assert future.date.min()>info['end']
    assert (future.lower<=future.forecast).all() and (future.forecast<=future.upper).all()
    assert json.loads((tmp_path/'manifest.json').read_text())['chosen_model']==info['chosen_model']
    with sqlite3.connect(tmp_path/'retailiq.sqlite') as db:
        assert db.execute('SELECT COUNT(*) FROM sales').fetchone()[0]==360
        assert db.execute('SELECT COUNT(*) FROM scores').fetchone()[0]==12
