"""Functional smoke of all page renderers using a minimal Streamlit stand-in.
This is NOT a real browser test; it can catch many Python UI wiring exceptions
on machines without Streamlit installed.
"""
from __future__ import annotations
import importlib
import sys
from types import ModuleType
from pathlib import Path
import pandas as pd
from mlstudio import data_manager as dm
from core.training import make_config,train


class Session(dict):
    def __getattr__(self,key):
        return self[key]


class UIStub(ModuleType):
    def __init__(self):
        super().__init__('streamlit')
        self.session_state=Session()
        self.sidebar=self
        self.messages=[]

    def __enter__(self):
        return self

    def __exit__(self,*args):
        return False

    def __getattr__(self,name):
        if name in {'form','expander','spinner'}:
            return lambda *a,**kw:self
        if name in {'columns','tabs'}:
            return lambda count,**kw:[self for _ in range(count if isinstance(count,int) else len(count))]
        if name in {'button','form_submit_button','download_button'}:
            return lambda *a,**kw:False
        if name in {'file_uploader'}:
            return lambda *a,**kw:None
        if name in {'selectbox','radio'}:
            def pick(label,options,index=0,key=None,**kw):
                choice=(None if index is None else list(options)[index])
                if key is not None:
                    choice=self.session_state.setdefault(key,choice)
                    if choice not in list(options):
                        choice=list(options)[0]
                        self.session_state[key]=choice
                return choice
            return pick
        if name=='multiselect':
            return lambda label,options,default=None,**kw:default if default is not None else []
        if name=='slider':
            return lambda label,min_value,max_value,value,*a,**kw:value
        if name=='number_input':
            return lambda label,value=0,**kw:value
        if name=='text_input':
            return lambda label,value='',**kw:value
        if name=='dataframe':
            return lambda *a,**kw:None
        if name=='error':
            return lambda message,*a,**kw:self.messages.append(('error',message))
        if name=='exception':
            return lambda message,*a,**kw:self.messages.append(('exception',message))
        return lambda *a,**kw:None


def test_all_pages_and_light_dark_smoke(monkeypatch):
    stub=UIStub()
    monkeypatch.setitem(sys.modules,'streamlit',stub)
    # Important: app imports occur only after the fake module is installed.
    from core import state
    app=importlib.import_module('app')
    app.main()
    assert 'page' in stub.session_state
    df=dm.load_sample('Iris Flowers')
    state.set_dataset('Iris Flowers',df)
    cfg=make_config(df,'species','classification',[x for x in df if x!='species'])
    state.set_config(cfg)
    result=train(df,cfg,['Logistic Regression'],'Iris Flowers')
    state.register_models(result)
    assert state.selected_model() is not None
    for theme in ('Light','Dark'):
        stub.session_state['theme']=theme
        for mode in ('Beginner','Advanced'):
            stub.session_state['mode']=mode
            for page in app.ROUTES:
                stub.session_state['page']=page
                app.main()
                assert not stub.messages, (theme,mode,page,stub.messages)
            for step in range(8):
                stub.session_state['page']='Build Model'
                stub.session_state['step']=step
                app.main()
                assert not stub.messages, (theme,mode,step,stub.messages)


def test_exported_prediction_app_smoke(monkeypatch,tmp_path):
    import io,zipfile,runpy
    from mlstudio import deployment as old_deployment
    stub=UIStub()
    stub.cache_resource=lambda fn:fn
    monkeypatch.setitem(sys.modules,'streamlit',stub)
    df=dm.load_sample('Iris Flowers')
    cfg=make_config(df,'species','classification',[x for x in df if x!='species'])
    tm=train(df,cfg,['Logistic Regression'],'Iris').models[0]
    data=old_deployment.deployable_app_zip(tm)
    with zipfile.ZipFile(io.BytesIO(data)) as zipfile_obj:
        zipfile_obj.extractall(tmp_path)
    runpy.run_path(str(tmp_path/'app.py'),run_name='__main__')
    assert not stub.messages


def test_theme_css_is_resolved_and_changes(monkeypatch):
    from core import theme
    captured=[]
    class Capture:
        def markdown(self,body,**kw):
            captured.append(body)
    monkeypatch.setitem(sys.modules,'streamlit',Capture())
    theme.apply_theme('Light')
    theme.apply_theme('Dark')
    assert '#F7F7F3' in captured[0] and '#151B19' in captured[1]
    assert '#296B4D' in captured[0] and '#83BA97' in captured[1]
    assert 'BUTTON_TEXT' not in captured[0] and 'BUTTON_TEXT' not in captured[1]
    assert '#FFFFFF' in captured[0]
