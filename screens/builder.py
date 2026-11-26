"""Eight-step, state-safe ML workflow: Upload → Explore → Quality → Prepare → Train → Evaluate → Predict → Export."""
from __future__ import annotations

import io
from html import escape
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core import theme
from core import state, training, navigation, data as source
from components import stepper, charts
from mlstudio import (data_manager as dm, dataset_doctor, recommender, models,
                      preprocessing as pp, predictions, evaluation as ev,
                      explainability, exports, deployment)


def render():
    ss=st.session_state
    idx=ss['step']
    if not state.is_step_allowed(idx):
        idx=navigation.maximum_step(bool(ss['dataset']),bool(ss['config']) and bool(ss['dataset']) and
            training.valid_config(ss['dataset']['df'],ss['config']),bool(state.active_models()))
        ss['step']=idx
    mode=ss['mode']
    st.markdown('<div class="studio-kicker">BUILD MODEL / '+mode.upper()+' WORKSPACE</div>',unsafe_allow_html=True)
    st.title('Build a machine learning model')
    st.caption('Follow the steps from a dataset to a downloadable prediction application.')
    stepper.render(idx)
    st.divider()
    title,desc=navigation.STEPS[idx]
    st.subheader(f'{idx+1:02d} · {title}')
    st.caption(desc)
    if mode=='Beginner':
        explanations=[
            'A dataset contains rows (examples) and columns (information about each example).',
            'Exploration helps you understand what each column contains before making assumptions.',
            'Data quality is about trust: missing values, repeated rows and suspicious identifiers deserve attention.',
            'A target is the answer your model learns to predict. Features are the inputs known at prediction time.',
            'Training fits patterns. Cross-validation checks them on different development-data folds.',
            'Metrics describe errors on held-out examples. No single score guarantees reliability in real life.',
            'Prediction applies the fitted pipeline to a new row without training the model again.',
            'Export packages your fitted model and a new prediction interface; online publishing is a separate step.',
        ]
        st.markdown('<div class="modelcraft-learning-tip"><strong>LEARN THE CONCEPT</strong>'
                    '<p>'+escape(explanations[idx])+'</p></div>',unsafe_allow_html=True)
    try:
        handlers=(upload,explore,quality,prepare,train,evaluate,predict,export)
        handlers[idx]()
    except (ValueError,KeyError,RuntimeError,dm.DatasetError,pp.ConfigError,predictions.PredictionError) as exc:
        theme.error(f'Unable to complete this step: {exc}')


def upload():
    left,right=st.columns([3,2],gap='large')
    with left:
        st.markdown('**Use your dataset**')
        file=st.file_uploader('CSV, TSV, TXT or XLSX · up to 20 MB',
                              type=['csv','tsv','txt','xlsx'],key='builder_uploader')
        if file is not None and st.button('Load uploaded dataset',type='primary'):
            result=source.load_upload(file)
            state.set_dataset(file.name,result.df,result.warnings)
            st.rerun()
    with right:
        st.markdown('**Or choose a teaching sample**')
        picked=st.selectbox('Practice dataset',list(dm.SAMPLES),key='builder_sample')
        st.caption(dm.SAMPLES[picked]['description'])
        if st.button('Load sample',type='primary',use_container_width=True):
            state.set_dataset(picked,dm.load_sample(picked))
            st.rerun()
    ds=st.session_state['dataset']
    if ds:
        theme.success(f"Loaded: {ds['name']} — {len(ds['df']):,} rows × {len(ds['df'].columns)} columns")
        for w in ds['warnings'][:5]:
            theme.warning(w)
        st.dataframe(ds['df'].head(12),hide_index=True,use_container_width=True)
    stepper.footer(0,bool(ds))


def explore():
    df=st.session_state['dataset']['df']
    c1,c2,c3=st.columns(3)
    c1.metric('Rows',f'{len(df):,}')
    c2.metric('Columns',len(df.columns))
    c3.metric('Missing cells',f'{int(df.isna().sum().sum()):,}')
    st.dataframe(df.head(30),use_container_width=True,hide_index=True)
    st.markdown('**Column summary**')
    st.dataframe(dm.column_summary(df),use_container_width=True,hide_index=True)
    st.markdown('**Explore a distribution**')
    col=st.selectbox('Column to visualize',list(df.columns),key='explore_col')
    charts.distribution(df,col)
    if st.session_state['mode']=='Advanced':
        with st.expander('Advanced: numeric correlations'):
            numeric=df.select_dtypes(include='number')
            if numeric.shape[1]>1:
                corr=numeric.iloc[:20000,:25].corr(numeric_only=True).round(2)
                charts.render_plot(px.imshow(corr,text_auto=True,aspect='auto',color_continuous_scale='BrBG'))
            else:
                st.caption('At least two numerical columns are needed.')
    stepper.footer(1,True)


def quality():
    df=st.session_state['dataset']['df']
    cfg=st.session_state['config']
    target=cfg.target if cfg else None
    diag=dataset_doctor.diagnose(df,target,cfg.problem_type if cfg else None)
    c1,c2,c3=st.columns(3)
    c1.metric('Dataset health (heuristic)',f'{diag.score}/100')
    c2.metric('Duplicate rows',diag.summary['duplicates'])
    c3.metric('Columns with missing values',diag.summary['missing_columns'])
    st.caption('The health score is a transparent teaching heuristic, not a scientifically validated rating or a model accuracy score.')
    st.markdown('**Diagnostics**')
    st.dataframe(diag.columns,hide_index=True,use_container_width=True)
    st.markdown('**Recommended reviews**')
    for issue in diag.warnings[:15]:
        st.markdown(f"**{issue['issue']}** — `{issue['column']}`  \n{issue['action']}")
    with st.expander('How is this score calculated?'):
        st.dataframe(pd.DataFrame([{'Source of deduction':k,'Points deducted':v} for k,v in
                                   diag.components.items()]),hide_index=True,use_container_width=True)
    if not diag.outliers.empty:
        with st.expander('Possible numerical outliers (IQR heuristic)'):
            st.dataframe(diag.outliers,hide_index=True,use_container_width=True)
    theme.info('Nothing has been automatically deleted or changed. Model preprocessing will fit only on training data.')
    stepper.footer(2,True)


def prepare():
    ss=st.session_state
    df=ss['dataset']['df']
    cfg=ss['config']
    name=ss['dataset']['name']
    hint=dm.SAMPLES.get(name,{}).get('target')
    initial_target=cfg.target if cfg else (hint if hint in df else df.columns[-1])
    columns=list(df.columns)
    st.markdown('**What do you want to predict?**')
    with st.form('prep_form'):
        target=st.selectbox('Target column (the answer)',columns,index=columns.index(initial_target))
        guess=pp.suggest_problem_type(df[target])
        problem=st.selectbox('Prediction task',['classification','regression'],
             index=['classification','regression'].index(cfg.problem_type if cfg else guess),
             format_func=lambda x:'Classification — predict a category' if x=='classification' else 'Regression — predict a number')
        exclusions=pp.suggest_exclusions(df,target)
        defaults=([col for col in cfg.features if col!=target] if cfg else
                 [col for col in df if col!=target and col not in exclusions])
        features=st.multiselect('Input features (known before the outcome)',[col for col in df if col!=target],
                                 default=[col for col in defaults if col in df and col!=target])
        if ss['mode']=='Advanced':
            st.caption('Advanced preprocessing — fitted separately inside each training/CV fold')
            c1,c2=st.columns(2)
            scaler=c1.selectbox('Numeric scaling',list(pp.SCALERS),
                                index=list(pp.SCALERS).index(cfg.scaler if cfg else 'standard'))
            num_imp=c2.selectbox('Missing numeric values',['median','mean','most_frequent'],
                                 index=['median','mean','most_frequent'].index(cfg.numeric_imputer if cfg else 'median'))
            enc=st.selectbox('Categorical encoding',['onehot','ordinal'],index=['onehot','ordinal'].index(cfg.encoding if cfg else 'onehot'))
            cat_imp='most_frequent'
            c3,c4=st.columns(2)
            test=c3.slider('Test set size',10,40,int(ss['test_size']*100),5)/100
            seed=c4.number_input('Random seed',min_value=0,max_value=100000,value=int(ss['seed']),step=1)
        else:
            scaler='standard';num_imp='median';cat_imp='most_frequent';enc='onehot';test=.2;seed=42
            st.caption('Recommended defaults: median imputation, most-frequent category, one-hot encoding and standard scaling. Test set: 20%.')
        submitted=st.form_submit_button('Save preprocessing & continue',type='primary')
    if exclusions:
        with st.expander('Potential features to review'):
            for name,why in list(exclusions.items())[:20]:
                st.write(f'**{name}** — {why}')
    if submitted:
        new_cfg=training.make_config(df,target,problem,features,scaler=scaler,
                    numeric_imputer=num_imp,categorical_imputer=cat_imp,encoding=enc)
        errors,warnings=pp.validate_config(df,new_cfg)
        for msg in warnings:
            theme.warning(msg)
        if errors:
            for msg in errors:
                theme.error(msg)
        else:
            state.set_config(new_cfg,test,seed)
            theme.success('Configuration saved. Train-test separation and the full preprocessing pipeline will be fitted safely.')
            st.rerun()
    if cfg is not None:
        st.markdown(f'**Saved configuration:** {cfg.problem_type} · {len(cfg.features)} features · target `{cfg.target}`')
    stepper.footer(3,training.valid_config(df,ss['config']))


def _cv_table(ms):
    rows=[]
    for m in ms:
        score=m.validation_score
        rows.append({'Algorithm':m.algorithm,'CV metric':m.validation_metric or 'unavailable',
                     'Mean CV':round(score,4) if score is not None else None,
                     'CV spread':round(m.validation_std,4) if m.validation_std is not None else None,
                     'Folds':m.validation_folds,'Train seconds':round(m.duration,2),
                     'Model ID':m.model_id})
    return pd.DataFrame(rows)


def _set_chosen():
    st.session_state['chosen_id']=st.session_state['selected_model_widget']


def train():
    ss=st.session_state; ds=ss['dataset']; cfg=ss['config']
    errs,warns=pp.validate_config(ds['df'],cfg)
    if errs:
        theme.error('; '.join(errs));return
    recs=recommender.recommend(ds['df'],cfg.problem_type,cfg.target,cfg.features)
    with st.expander('Why this algorithm — and why not the others?', expanded=ss['mode']=='Beginner'):
        st.caption('These are transparent rules based on dataset size, input features and task type, not measured accuracy. Every listed algorithm remains available for comparison.')
        st.write(f"**Dataset context:** {len(ds['df']):,} rows · {len(cfg.features)} selected features · {cfg.problem_type.title()} task.")
        for a in recommender.compare_algorithms(ds['df'], cfg.problem_type, cfg.target, cfg.features):
            st.markdown(f'**{a.priority}. {a.algorithm}**' + (' — suggested starting point' if a.priority == 1 else ' — alternative'))
            st.write('**Why use it:** ' + a.why_considered)
            st.write('**Why it is not automatically preferred:** ' + a.why_not_first)
            st.caption('Limitations: ' + a.caution)
        opposite = 'regression' if cfg.problem_type == 'classification' else 'classification'
        st.caption(f'Algorithms for {opposite} are not shown because they predict a different type of target. Every compatible model above can be trained if you select it.')
        st.button('Suggest a clearer explanation', on_click=state.navigate,
                  args=('Help & Feedback',), key='algorithm_explanation_feedback')
    choices=list(models.registry(cfg.problem_type))
    suggested=recs[0].algorithm if recs else choices[0]
    st.markdown('**Choose algorithms**')
    if ss['mode']=='Beginner':
        selected=[st.selectbox('Algorithm',choices,index=choices.index(suggested),key='beginner_algorithm')]
        st.caption('One algorithm at a time. Switch to Advanced for comparisons and tuning.')
    else:
        selected=st.multiselect('Train up to five algorithms',choices,
                         default=[r.algorithm for r in recs[:2]],max_selections=5)
        st.caption('Each model is evaluated on the same train/test split. Selection uses training-fold CV only.')
    for warning in warns[:4]: theme.warning(warning)
    if st.button('Train model' if ss['mode']=='Beginner' else 'Train selected models',type='primary',disabled=not selected):
        with st.spinner('Fitting pipelines and cross-validating on the development data...'):
            result=training.train(ds['df'],cfg,selected,ds['name'],ss['test_size'],ss['seed'])
        state.register_models(result)
        if result.models: theme.success(f"Trained {len(result.models)} model(s). Select the final model below.")
        else: theme.error('Training failed. Review the reasons below.')
    for note in ss['training_warnings'][:6]: theme.warning(note)
    ms=state.active_models()
    if ms:
        st.markdown('**Validation leaderboard — no test metrics used for ranking**')
        ranked=training.rank_by_validation(ms)
        st.dataframe(_cv_table(ranked).drop(columns=['Model ID']),hide_index=True,use_container_width=True)
        if all(m.validation_score is None for m in ms):
            theme.warning('Cross-validation unavailable. No data-backed ranking is possible; choose a model as a tentative demo, not a proven winner.')
        if len({m.validation_metric for m in ms if m.validation_score is not None})>1:
            theme.warning('Different CV scorers must not be directly ranked together.')
        ids=[m.model_id for m in ranked]
        selected_id=ss['chosen_id'] if ss['chosen_id'] in ids else ids[0]
        if ss.get('selected_model_widget_pending') in ids:
            ss['selected_model_widget']=ss.pop('selected_model_widget_pending')
        elif ss.get('selected_model_widget') not in ids:
            ss['selected_model_widget']=selected_id
        st.selectbox('Model to evaluate and deploy',ids,
           format_func=lambda value:next(m.algorithm for m in ranked if m.model_id==value),
           index=ids.index(selected_id),key='selected_model_widget',on_change=_set_chosen)
        ss['chosen_id']=st.session_state['selected_model_widget']
        if ss['mode']=='Advanced':
            with st.expander('Advanced: controlled hyperparameter search'):
                chosen=state.selected_model()
                if chosen:
                    st.caption('Runs up to 4 random configurations × 3 CV folds. Tuned CV scores are optimistic; recheck independently.')
                    base=chosen.base_algorithm
                    grid=models.TUNING_GRIDS[cfg.problem_type].get(base,{})
                    tiny={key:values[:2] for key,values in list(grid.items())[:2]}
                    if tiny and st.button(f'Tune {base} with small search',key='tune_button'):
                        with st.spinner('Tuning pipeline within the training data...'):
                            tuned=models.tune_model(ds['df'],cfg,base,tiny,method='random',cv=3,n_iter=4,
                               test_size=ss['test_size'],random_state=ss['seed'],dataset_name=ds['name'],
                               dataset_fingerprint=ds['fingerprint'])
                        ss['models'].append(tuned)
                        ss['chosen_id']=tuned.model_id
                        ss['selected_model_widget_pending']=tuned.model_id
                        from mlstudio.experiments import make_record
                        ss['records'].append(make_record(tuned))
                        theme.success('Tuned model trained. Return to this step or continue to evaluate it.')
                        st.rerun()
        theme.info('The final held-out test metrics appear in the next step. Do not use them to repeatedly re-select a model.')
    stepper.footer(4,bool(ms) and bool(state.selected_model()))


def evaluate():
    tm=state.selected_model()
    if tm is None:
        theme.warning('Select a trained model in Step 5 first.');return
    st.markdown(f'**Selected model:** {tm.algorithm}')
    score=tm.validation_score
    cv_label='Macro F1' if tm.problem_type=='classification' else 'RMSE'
    if score is not None:
        st.caption(f"Training-only cross-validation: {cv_label} = {(-score if tm.problem_type=='regression' else score):.4f} across {tm.validation_folds} folds. Final test data were not used to rank models.")
    else:
        theme.warning('This model has no valid cross-validation estimate.')
    st.markdown('**Held-out test results**')
    keys=['accuracy','precision_macro','recall_macro','f1_macro'] if tm.problem_type=='classification' else ['r2','mae','rmse','mse']
    cols=st.columns(4)
    for c,key in zip(cols,keys):
        value=tm.metrics.get(key)
        c.metric(ev.metric_label(key),f'{value:.3f}' if value is not None else 'n/a')
    with st.expander('What do these metrics mean?',expanded=st.session_state['mode']=='Beginner'):
        for key in keys:
            st.write('**'+ev.metric_label(key)+'** — '+ev.METRIC_INFO[key][2])
    if tm.problem_type=='classification':
        labels=tm.details.get('classes',[])
        confusion=tm.details.get('confusion_matrix')
        if confusion is not None:
            fig=go.Figure(go.Heatmap(z=confusion,x=labels,y=labels,colorscale='Greens',
                      text=confusion,texttemplate='%{text}',showscale=False))
            fig.update_layout(xaxis_title='Predicted label',yaxis_title='Actual label',title='Confusion matrix')
            charts.render_plot(fig)
        if tm.details.get('per_class') is not None:
            st.dataframe(tm.details['per_class'],hide_index=True,use_container_width=True)
        if tm.metrics.get('roc_auc') is not None:
            st.metric('ROC-AUC',f"{tm.metrics['roc_auc']:.3f}")
    else:
        fig=px.scatter(x=tm.y_test,y=tm.y_pred,labels={'x':'Actual','y':'Predicted'},title='Actual versus predicted')
        mn=min(float(min(tm.y_test)),float(min(tm.y_pred)))
        mx=max(float(max(tm.y_test)),float(max(tm.y_pred)))
        fig.add_shape(type='line',x0=mn,x1=mx,y0=mn,y1=mx,line=dict(dash='dash',color='#7F9E8E'))
        charts.render_plot(fig)
        residual=pd.DataFrame({'Prediction error':tm.y_test-tm.y_pred})
        charts.render_plot(px.histogram(residual,x='Prediction error',title='Residual distribution'))
    st.markdown('**How does the model use features?**')
    imp,message=explainability.global_importance(tm,st.session_state['dataset']['df'])
    st.caption(message)
    if imp is not None and not imp.empty:
        value_col=next((c for c in imp.columns if c!='Feature'),'Importance')
        charts.render_plot(px.bar(imp.head(12).iloc[::-1],x=value_col,y='Feature',orientation='h',title='Top feature signals'))
    for w in ev.model_warnings(tm)[:5]:
        theme.warning(w['text'])
    st.caption('Associations and explanations are not proof of causation. Test performance is not a guarantee.')
    stepper.footer(5,True)


def _feature_inputs(tm,prefix):
    raw={}
    for col in tm.config.features:
        schema=tm.feature_schema[col]
        if schema['kind']=='numeric':
            raw[col]=st.number_input(col,value=float(schema.get('median',0)),key=prefix+'_input_'+col)
        else:
            opts=schema.get('categories',[])
            if opts and schema.get('n_unique',0)<=len(opts):
                raw[col]=st.selectbox(col,opts,key=prefix+'_input_'+col)
            else:
                raw[col]=st.text_input(col,value=opts[0] if opts else '',key=prefix+'_input_'+col)
    return raw


def predict():
    tm=state.selected_model()
    if tm is None: theme.warning('Train a model first.');return
    st.caption(f'Using fitted {tm.algorithm} pipeline · {len(tm.config.features)} required features')
    single,batch=st.tabs(['Single prediction','Batch CSV prediction'])
    with single:
        with st.form('single_prediction_form'):
            values=_feature_inputs(tm,'single')
            submitted=st.form_submit_button('Predict now',type='primary')
        if submitted:
            result=predictions.predict_single(tm,values)
            theme.success('Predicted outcome: '+str(result['prediction']))
            if result['probabilities']:
                st.dataframe(pd.DataFrame([{'Class':name,'Probability':prob} for name,prob in result['probabilities'].items()]),hide_index=True)
                st.caption('Probabilities may not be calibrated.')
            for w in result['warnings']: theme.warning(w)
    with batch:
        st.download_button('Download CSV input template',
             data=pd.DataFrame(columns=tm.config.features).to_csv(index=False).encode('utf-8'),
             file_name='prediction_input_template.csv',mime='text/csv')
        file=st.file_uploader('Upload prediction CSV (max 10 MB)',type=['csv'],key='batch_upload')
        if file is not None and st.button('Run batch predictions'):
            if file.size>10*1024*1024: theme.error('Prediction CSV exceeds 10 MB.')
            else:
                try:
                    new_df=pd.read_csv(io.BytesIO(file.getvalue()))
                    if len(new_df)>source.MAX_PREDICTION_ROWS:
                        theme.error('Please use batches of at most 20,000 rows.')
                    else:
                        result,report=predictions.predict_batch(tm,new_df)
                        theme.success(f"Predicted {report['predicted']} of {report['rows']} rows")
                        st.dataframe(result.head(100),use_container_width=True,hide_index=True)
                        st.download_button('Download predictions.csv',result.to_csv(index=False),
                                           file_name='predictions.csv',mime='text/csv')
                except (ValueError,predictions.PredictionError,pd.errors.ParserError) as exc:
                    theme.error(f'Cannot predict: {exc}')
    stepper.footer(6,True)


def export():
    tm=state.selected_model()
    if tm is None: theme.info('Train and choose a model first.');return
    st.write(f'**Ready:** {tm.algorithm} trained on {tm.dataset_name}')
    st.download_button('Download standalone prediction app (.zip)',
                       data=deployment.deployable_app_zip(tm),file_name='my_ml_prediction_app.zip',
                       mime='application/zip',type='primary',use_container_width=True)
    c1,c2=st.columns(2)
    c1.download_button('Model-only bundle (.zip)',exports.model_bundle_zip(tm),
                       file_name='model_bundle.zip',mime='application/zip',use_container_width=True)
    c2.download_button('Evaluation report (.md)',exports.report_markdown(tm),
                       file_name='model_report.md',mime='text/markdown',use_container_width=True)
    theme.info('Publishing is manual. Extract the ZIP, test locally, then publish in your own GitHub repository and deploy with Streamlit Community Cloud.')
    st.markdown('**What the prediction app ZIP contains**')
    st.code('app.py\nmodel.joblib\nmetadata.json\nrequirements.txt\nREADME.md',language='text')
    theme.warning('Joblib bundles are executable pickles. Never load model files from people you do not trust. Do not publish models derived from confidential data.')
    stepper.footer(7)
