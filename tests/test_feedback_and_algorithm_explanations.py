from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import pandas as pd
import pytest
from mlstudio import recommender, data_manager
from core import support, navigation

ROOT=Path(__file__).resolve().parents[1]


def test_all_classification_algorithms_are_explained():
    df=data_manager.load_sample('Iris Flowers')
    features=[c for c in df if c!='species']
    explanations=recommender.compare_algorithms(df,'classification','species',features)
    from mlstudio.models import registry
    assert {x.algorithm for x in explanations}==set(registry('classification'))
    assert explanations[0].priority==1
    assert all(x.why_considered and x.why_not_first and x.caution for x in explanations)
    assert any(x.algorithm=='K-Nearest Neighbors' and x.priority>4 for x in explanations)


def test_all_regression_algorithms_are_explained():
    df=data_manager.load_sample('House Prices (synthetic)')
    features=[c for c in df if c not in {'price'}]
    explanations=recommender.compare_algorithms(df,'regression','price',features)
    from mlstudio.models import registry
    assert {x.algorithm for x in explanations}==set(registry('regression'))


def test_algorithm_explanations_reflect_large_wide_data():
    df=pd.DataFrame({f'feature_{i}':list(range(101)) for i in range(32)})
    df['outcome']=[0]*96+[1]*5
    explanations=recommender.compare_algorithms(df,'classification','outcome',[c for c in df if c!='outcome'])
    knn=next(x for x in explanations if x.algorithm=='K-Nearest Neighbors')
    assert '30 input features' in knn.why_not_first
    assert 'imbalanced' in knn.why_not_first


def test_support_email_configuration_and_validation():
    assert support.support_email(environ={'MODELCRAFT_SUPPORT_EMAIL':'owner@example.com'})=='owner@example.com'
    assert support.support_email(environ={},secrets={'MODELCRAFT_SUPPORT_EMAIL':'developer@example.org'})=='developer@example.org'
    assert support.support_email(environ={},secrets={}) is None
    assert support.support_email(environ={'MODELCRAFT_SUPPORT_EMAIL':'bad\r\nBcc:spam@example.com'}) is None


def test_support_email_safe_mailto_draft():
    title,body=support.draft_message('Feature suggestion','Please add a feature about different evaluation metrics!', 'student@example.com')
    url=support.mailto_link('owner@example.com',title,body)
    parsed=urlsplit(url)
    assert parsed.scheme=='mailto' and parsed.path=='owner@example.com'
    qs=parse_qs(parsed.query)
    assert qs['subject']==[title]
    assert qs['body']==[body]
    assert 'student@example.com' in body
    assert 'Open email app' in (ROOT/'screens/feedback.py').read_text()


@pytest.mark.parametrize('message', ['', 'too short', 'x'*1501])
def test_invalid_feedback_is_rejected(message):
    with pytest.raises(ValueError):
        support.draft_message('Bug report',message)


def test_feedback_route_integrated_without_native_pages():
    assert 'Help & Feedback' in navigation.PAGES
    # Inspect the route declaration without requiring Streamlit in this test environment.
    assert "'Help & Feedback':feedback.render" in (ROOT/'app.py').read_text()
    assert not (ROOT/'pages').exists()
