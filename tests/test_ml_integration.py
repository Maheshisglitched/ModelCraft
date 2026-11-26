import io
import zipfile
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from mlstudio import data_manager as dm, dataset_doctor, predictions, learning, deployment
from core.training import make_config,train,valid_config,rank_by_validation,current_model

@pytest.fixture(scope='module')
def iris_run():
    df=dm.load_sample('Iris Flowers')
    cfg=make_config(df,'species','classification',[c for c in df if c!='species'])
    outcome=train(df,cfg,['Logistic Regression','Decision Tree'],'Iris Flowers')
    assert not outcome.failures
    assert len(outcome.models)==2
    return df,cfg,outcome

@pytest.fixture(scope='module')
def house_run():
    df=dm.load_sample('House Prices (synthetic)')
    features=[c for c in df if c!='price' and c not in __import__('mlstudio.preprocessing',fromlist=['suggest_exclusions']).suggest_exclusions(df,'price')]
    cfg=make_config(df,'price','regression',features)
    outcome=train(df,cfg,['Linear Regression'],'Houses')
    assert not outcome.failures
    return df,cfg,outcome


def test_iris_cv_and_test_evaluation(iris_run):
    df,cfg,outcome=iris_run
    assert valid_config(df,cfg)
    for model in outcome.models:
        assert model.validation_metric=='f1_macro'
        assert model.validation_folds>=2
        assert model.metrics['accuracy']>=0
        assert model.n_train+model.n_test==len(df)
        assert current_model(model,df,cfg,.2,42)
    ranked=rank_by_validation(outcome.models)
    assert ranked[0].validation_score>=ranked[1].validation_score


def test_iris_single_and_batch_predictions(iris_run):
    df,cfg,outcome=iris_run
    tm=outcome.models[0]
    row=df.iloc[0][cfg.features].to_dict()
    one=predictions.predict_single(tm,row)
    assert isinstance(one['prediction'],str)
    batch,report=predictions.predict_batch(tm,df[cfg.features].head(4))
    assert report['predicted']==4
    assert batch.loc[0,'prediction']==one['prediction']


def test_regression_workflow(house_run):
    df,cfg,outcome=house_run
    tm=outcome.models[0]
    assert tm.problem_type=='regression'
    assert tm.validation_metric=='neg_root_mean_squared_error'
    assert tm.metrics['rmse']>=0
    assert tm.metrics['mae']>=0
    row=df.iloc[0][cfg.features].to_dict()
    # Input helper uses medians for missing values; choose a complete row to predict.
    row={c:(tm.feature_schema[c]['median'] if tm.feature_schema[c]['kind']=='numeric' and pd.isna(v) else
           tm.feature_schema[c]['categories'][0] if pd.isna(v) else v) for c,v in row.items()}
    assert isinstance(predictions.predict_single(tm,row)['prediction'],(float,int))


def test_invalid_target_leakage_rejected():
    df=dm.load_sample('Iris Flowers')
    cfg=make_config(df,'species','classification',['species','sepal_length_cm'])
    assert not valid_config(df,cfg)


def test_data_health_non_mutating():
    df=dm.load_sample('Customer Churn (synthetic)')
    before=df.copy(deep=True)
    d=dataset_doctor.diagnose(df,'churned','classification')
    assert 0<=d.score<=100
    assert len(d.columns)==len(df.columns)
    assert isinstance(d.warnings,list)
    pd.testing.assert_frame_equal(df,before)


def test_exported_pipeline_matches_source(iris_run):
    df,cfg,outcome=iris_run
    tm=outcome.models[0]
    data=deployment.deployable_app_zip(tm)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert {'app.py','model.joblib','metadata.json','requirements.txt','README.md'}<=set(z.namelist())
        model=joblib.load(io.BytesIO(z.read('model.joblib')))
        meta=json.loads(z.read('metadata.json'))
        assert meta['features']==cfg.features
        assert z.read('app.py').count(b'file_uploader')==1
        X=df[cfg.features].head(10)
        np.testing.assert_array_equal(model.predict(X),tm.pipeline.predict(X))


def test_training_config_change_marks_model_stale(iris_run):
    df,cfg,outcome=iris_run
    assert not current_model(outcome.models[0],df,cfg,.3,42)
    assert not current_model(outcome.models[0],df,cfg,.2,99)


def test_lessons_and_quizzes_exist():
    lessons=learning.lessons()
    assert len(lessons)>=8
    for lesson in lessons:
        answers=[q['answer'] for q in lesson['quiz']]
        score,total,results=learning.grade(lesson['id'],answers)
        assert score==total==len(answers)
        assert all(results)


def test_bad_csv_rejected():
    with pytest.raises(dm.DatasetError):
        dm.load_uploaded(b'', 'empty.csv')
    with pytest.raises(dm.DatasetError):
        dm.load_uploaded(b'{}', 'example.json')
