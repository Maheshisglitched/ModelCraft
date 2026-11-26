"""Theme contrast + state synchronization regressions."""
import sys
from core import theme


def test_secondary_button_colors_in_both_themes(monkeypatch):
    class Fake:
        text = ''
        def markdown(self, value, **kw):
            self.text = value
    fake=Fake()
    monkeypatch.setitem(sys.modules, 'streamlit', fake)
    for mode, bg, fg in [('Light','#FFFFFF','#20312A'), ('Dark','#202924','#EDF4EF')]:
        theme.apply_theme(mode)
        assert 'stBaseButton-secondary' in fake.text
        assert f'background:{bg}!important; color:{fg}!important' in fake.text

def test_theme_choice_does_not_overwrite_saved_preference(monkeypatch):
    from tests.test_ui_mock_smoke import UIStub
    stub=UIStub()
    monkeypatch.setitem(sys.modules, 'streamlit',stub)
    from components import sidebar
    monkeypatch.setattr(sidebar,'st',stub)
    from core import state
    monkeypatch.setattr(state,'st',stub)
    state.init()
    stub.session_state['theme']='Dark'
    sidebar.render()
    assert stub.session_state['theme_control']=='Dark'
    assert stub.session_state['theme']=='Dark'
    stub.session_state['page']='Learning Hub'
    sidebar.render()
    assert stub.session_state['theme']=='Dark'
    stub.session_state['theme_control']='Light'
    sidebar._change_theme()
    assert stub.session_state['theme']=='Light'
