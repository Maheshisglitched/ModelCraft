from core.navigation import PAGES, STEPS,can_enter,maximum_step
from core.theme import PALETTES
from core.training import rank_by_validation
from types import SimpleNamespace


def test_navigation_has_permanent_entries():
    assert len(PAGES)==8
    assert PAGES[1]=='Build Model'
    assert 'Export & Deploy' in PAGES


def test_all_eight_steps_are_in_order():
    assert len(STEPS)==8
    assert [x[0] for x in STEPS]==['Upload','Explore','Data Quality','Prepare','Train','Evaluate','Predict','Export']


def test_step_gates():
    assert maximum_step(False,False,False)==0
    assert maximum_step(True,False,False)==3
    assert maximum_step(True,True,False)==4
    assert maximum_step(True,True,True)==7
    assert not can_enter(7,True,True,False)
    assert not can_enter(8,True,True,True)


def test_dual_theme_has_complete_tokens():
    required={'bg','panel','sidebar','text','muted','border','accent','subtle','button_text'}
    for name in ['Light','Dark']:
        assert required.issubset(PALETTES[name])
    assert PALETTES['Light']!=PALETTES['Dark']


def test_ranking_uses_cv_not_test_metrics():
    a=SimpleNamespace(model_id='1',validation_score=.72,validation_metric='f1_macro',metrics={'accuracy':.99})
    b=SimpleNamespace(model_id='2',validation_score=.81,validation_metric='f1_macro',metrics={'accuracy':.50})
    assert rank_by_validation([a,b])[0].model_id=='2'


def test_mixed_cv_scoring_not_ranked():
    a=SimpleNamespace(model_id='1',validation_score=.81,validation_metric='f1_macro')
    b=SimpleNamespace(model_id='2',validation_score=.92,validation_metric='accuracy')
    assert rank_by_validation([a,b])==[a,b]
