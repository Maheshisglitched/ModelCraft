import json
import pandas as pd
import streamlit as st
from core import theme
from mlstudio import exports


def render():
    st.markdown('<div class="studio-kicker">TRACK / EXPERIMENTS</div>',unsafe_allow_html=True)
    st.title('Experiment history')
    st.caption('Session-only records. No shared database, no automatic storage of private datasets.')
    records=st.session_state['records']
    if not records:
        theme.info('No experiments yet. Train your first model in Build Model.')
        return
    rows=[]
    for r in reversed(records):
        val=r.get('validation_score')
        if val is None: score='Unavailable'
        elif r.get('validation_metric')=='neg_root_mean_squared_error':score=f'RMSE {abs(val):.3f}'
        else:score=f'{r.get("validation_metric")}: {val:.3f}'
        rows.append({'Algorithm':r.get('algorithm'),'Dataset':r.get('dataset_name'),
                     'Task':r.get('problem_type'),'Validation':score,'Date':r.get('timestamp'),
                     'Training seconds':round(r.get('duration_s',0),2)})
    st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    st.download_button('Download experiment history (CSV)',
                       data=exports.experiments_csv(records),file_name='mlstudio_experiments.csv',
                       mime='text/csv')
    with st.expander('Detailed run metadata (JSON)'):
        st.download_button('Download JSON',json.dumps(records,indent=2,default=str),
                           file_name='experiment_history.json',mime='application/json')
    theme.info('Validation metrics are used for choosing models. Test metrics are for final evaluation, not iterative ranking.')
