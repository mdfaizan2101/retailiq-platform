"""Public synthetic demo entrypoint; use dashboard.py for private local artifacts."""
import os
from pathlib import Path
import streamlit as st
from retailiq.data import synthetic
from retailiq.v1 import run

@st.cache_resource
def demo():
    root=Path('artifacts/demo-v1')
    run(synthetic(224,1,4),root,'Synthetic hosted demo')
    return str(root)

os.environ['RETAILIQ_ARTIFACTS']=demo()
import runpy
runpy.run_path(str(Path(__file__).with_name("dashboard.py")),run_name="__main__")
