"""Logo, branding and contrast regressions raised during Windows testing."""
from pathlib import Path
import ast
import sys
from PIL import Image
from core import theme
ROOT = Path(__file__).resolve().parents[1]


def test_first_layered_logo_is_used_and_readable_wordmark_is_theme_native():
    icon=ROOT/'assets/modelcraft_icon.png'
    assert icon.exists()
    assert Image.open(icon).size == (128,128)
    assert (ROOT/'assets/modelcraft_layered_original.png').exists()
    code=(ROOT/'components/sidebar.py').read_text(encoding='utf-8')
    assert "modelcraft_icon.png" in code
    assert "modelcraft-name" in code
    assert "ML Studio Pro" not in code
    assert "◩" not in code


def test_new_theme_css_covers_callouts_inputs_buttons_and_labels(monkeypatch):
    class Fake:
        css=''
        def markdown(self, css, **kwargs):
            self.css=css
    fake=Fake()
    monkeypatch.setitem(sys.modules,'streamlit',fake)
    for name in ('Light','Dark'):
        theme.apply_theme(name)
        css=fake.css
        assert 'modelcraft-learning-tip' in css
        assert 'stFileUploaderDropzone' in css
        assert 'stAlert' in css
        assert 'stBaseButton-secondary' in css
        assert 'modelcraft-name' in css
        assert 'TEXT' not in css and 'PANEL' not in css and 'ACCENT' not in css
        assert theme.palette(name)['text'] in css


def test_builder_uses_theme_safe_learning_tip():
    code=(ROOT/'screens/builder.py').read_text(encoding='utf-8')
    assert 'modelcraft-learning-tip' in code
    assert "st.info('**Learn the concept:" not in code
    ast.parse(code)


def test_app_name_and_custom_navigation_are_consistent():
    code=(ROOT/'app.py').read_text(encoding='utf-8')
    assert "page_title='ModelCraft" in code
    assert "from screens import" in code
    assert not (ROOT/'pages').exists()
    assert 'ModelCraft' in (ROOT/'start_windows.bat').read_text(encoding='utf-8')


def test_wcag_text_contrast_above_aa_in_both_modes():
    from core.theme import PALETTES
    def luma(hex_rgb):
        rgb=[int(hex_rgb[i:i+2],16)/255 for i in (1,3,5)]
        vals=[v/12.92 if v<=0.04045 else ((v+0.055)/1.055)**2.4 for v in rgb]
        return vals[0]*.2126+vals[1]*.7152+vals[2]*.0722
    def contrast(a,b):
        x,y=sorted((luma(a),luma(b)))
        return (y+.05)/(x+.05)
    for name, colors in PALETTES.items():
        for surface in ('bg','panel','sidebar','subtle'):
            assert contrast(colors['text'],colors[surface])>=4.5,(name,surface)
        assert contrast(colors['button_text'],colors['accent'])>=4.5,name
