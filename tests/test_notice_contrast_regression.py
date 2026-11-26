"""Regression for nearly invisible Streamlit notification text in ModelCraft Dark Mode."""
from pathlib import Path
import sys
from core import theme

ROOT=Path(__file__).resolve().parents[1]


def _luminance(hex_color):
    vals=[int(hex_color[i:i+2],16)/255.0 for i in (1,3,5)]
    vals=[v/12.92 if v<=0.04045 else ((v+0.055)/1.055)**2.4 for v in vals]
    return .2126*vals[0]+.7152*vals[1]+.0722*vals[2]


def _contrast(a,b):
    v1,v2=sorted((_luminance(a),_luminance(b)))
    return (v2+.05)/(v1+.05)


def test_notice_backgrounds_all_have_accessible_text_contrast():
    for mode,palette in theme.PALETTES.items():
        for name,(background,border) in theme.NOTICE_PALETTES[mode].items():
            assert _contrast(palette['text'],background)>=4.5,(mode,name)
            assert _contrast(border,background)>=3.0,(mode,name)


def test_each_theme_generates_concrete_non_placeholder_notice_css(monkeypatch):
    class Fake:
        last=''
        def markdown(self,html,**kwargs):
            self.last=html
    f=Fake()
    monkeypatch.setitem(sys.modules,'streamlit',f)
    for mode in ('Light','Dark'):
        theme.apply_theme(mode)
        css=f.last
        assert '.modelcraft-notice--success' in css
        assert 'color:' + theme.PALETTES[mode]['text'] in css
        for name,(bg,border) in theme.NOTICE_PALETTES[mode].items():
            assert f'.modelcraft-notice--{name}' in css
            assert f'background:{bg}' in css
            assert f'border-left-color:{border}' in css
        for token in ('WARNING_BG','WARNING_BORDER','SUCCESS_BG','SUCCESS_BORDER','ERROR_BG','ERROR_BORDER','INFO_BG','INFO_BORDER'):
            assert token not in css


def test_notice_is_safe_to_render_dataset_names_and_errors(monkeypatch):
    class Fake:
        last=''
        kwargs=None
        def markdown(self,html,**kwargs):
            self.last=html
            self.kwargs=kwargs
    f=Fake()
    monkeypatch.setitem(sys.modules,'streamlit',f)
    for kind in ('info','warning','success','error'):
        theme.notice('<img src=x onerror=alert(1)>',kind)
        assert '<img src=' not in f.last
        assert '&lt;img src=' in f.last
        assert f'modelcraft-notice--{kind}' in f.last
        assert f.kwargs['unsafe_allow_html'] is True


def test_main_app_has_no_native_builtin_notices():
    for area in ('screens','components'):
        for file in (ROOT/area).glob('*.py'):
            if file.name=='__init__.py':continue
            source=file.read_text(encoding='utf-8')
            for native in ('st.success(', 'st.info(', 'st.warning(', 'st.error('):
                assert native not in source,(file,native)
    assert not (ROOT/'pages').exists()
