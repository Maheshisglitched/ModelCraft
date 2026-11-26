"""Session-scoped state. Critically, page navigation NEVER uses a Streamlit widget key."""
from __future__ import annotations
import streamlit as st
from mlstudio import data_manager
from core import navigation
from core import training


def init():
    ss=st.session_state
    for key, value in {
        'page':'Home','step':0,'mode':'Beginner','theme':'Light','dataset':None,
        'config':None,'models':[],'chosen_id':None,'test_size':0.2,'seed':42,
        'records':[],'lesson_scores':{},'training_warnings':[],
    }.items():
        if key not in ss:
            ss[key]=value.copy() if isinstance(value,(dict,list)) else value


def navigate(page):
    if page in navigation.PAGES:
        st.session_state['page']=page


def go_step(index):
    if is_step_allowed(index):
        st.session_state['step']=index
        st.session_state['page']='Build Model'


def set_dataset(name, df, warnings=None):
    st.session_state['dataset']={
        'name':name, 'df':df.copy(), 'fingerprint':data_manager.dataset_fingerprint(df),
        'warnings':list(warnings or [])}
    st.session_state['config']=None
    st.session_state['models']=[]
    st.session_state['chosen_id']=None
    st.session_state['test_size']=0.2
    st.session_state['seed']=42
    st.session_state['step']=1


def set_config(cfg, test_size=.2, seed=42):
    ss=st.session_state
    previous=ss.get('config')
    changed=(previous is None or previous.to_dict()!=cfg.to_dict() or
             abs(ss['test_size']-test_size)>1e-9 or ss['seed']!=seed)
    ss['config']=cfg
    ss['test_size']=float(test_size)
    ss['seed']=int(seed)
    if changed:
        ss['models']=[]
        ss['chosen_id']=None
    ss['step']=4


def active_models():
    ss=st.session_state
    ds=ss.get('dataset')
    cfg=ss.get('config')
    if not ds:
        return []
    return [m for m in ss['models'] if training.current_model(
        m,ds['df'],cfg,ss['test_size'],ss['seed'])]


def selected_model():
    ms=active_models()
    selected=st.session_state.get('chosen_id')
    return next((m for m in ms if m.model_id==selected),None)


def is_step_allowed(index):
    ss=st.session_state
    ds=ss.get('dataset')
    has_config=bool(ds and training.valid_config(ds['df'], ss.get('config')))
    return navigation.can_enter(index,bool(ds),has_config,bool(active_models()))


def register_models(outcome):
    from mlstudio import experiments
    ss=st.session_state
    ss['models']=list(outcome.models)
    ss['selected_model_widget_pending']=None
    ss['training_warnings']=list(outcome.notes)+list(outcome.failures.values())
    if outcome.models:
        ranked=training.rank_by_validation(outcome.models)
        ss['chosen_id']=ranked[0].model_id
        ss['selected_model_widget_pending']=ranked[0].model_id
        ss['records'].extend(experiments.make_record(m) for m in outcome.models)
        ss['step']=5
