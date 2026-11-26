import pandas as pd
import numpy as np
import pytest
from mlstudio import data_manager as dm,models,preprocessing as pp,predictions
from core.training import make_config,train


def test_multiclass_stratified_split():
    df=dm.load_sample('Iris Flowers')
    cfg=make_config(df,'species','classification',[col for col in df if col!='species'])
    split=models.prepare_split(df,cfg,0.2,42)
    assert split.y_train.value_counts().nunique()==1
    assert split.y_test.value_counts().nunique()==1


def test_small_dataset_reports_class_issues():
    df=pd.DataFrame({'x':list(range(20)),'outcome':[0]*19+[1]})
    cfg=make_config(df,'outcome','classification',['x'])
    errors,_=pp.validate_config(df,cfg)
    assert errors


def test_invalid_dataset_name_rejected():
    with pytest.raises(dm.DatasetError):
        dm.load_sample('Not a sample')


def test_ordinal_encoder_trains_fold_specific_categories():
    df=dm.load_sample('Customer Churn (synthetic)').head(180)
    features=[x for x in df if x!='churned' and x not in pp.suggest_exclusions(df,'churned')]
    cfg=make_config(df,'churned','classification',features,encoding='ordinal')
    out=train(df,cfg,['Logistic Regression'],'Churn example')
    assert out.models, out.failures


def test_small_random_search_tuning():
    df=dm.load_sample('Iris Flowers')
    cfg=make_config(df,'species','classification',[col for col in df if col!='species'])
    result=models.tune_model(df,cfg,'Logistic Regression',{'C':[.1,1.0]},
          method='random',n_iter=2,cv=3,dataset_name='Iris',
          dataset_fingerprint=dm.dataset_fingerprint(df))
    assert result.tuned
    assert result.validation_score is not None
    assert result.validation_folds==3
    assert 'C' in result.tuning['best_params']


def test_invalid_prediction_cols_rejected():
    df=dm.load_sample('Iris Flowers')
    cfg=make_config(df,'species','classification',[col for col in df if col!='species'])
    tm=train(df,cfg,['Logistic Regression'],'Iris').models[0]
    with pytest.raises(predictions.PredictionError):
        predictions.predict_batch(tm,pd.DataFrame({'wrong':[1,2]}))
