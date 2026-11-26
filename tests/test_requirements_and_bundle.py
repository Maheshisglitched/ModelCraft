from pathlib import Path
import ast
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def test_app_dependencies_exclude_dev_only_packages():
    main=(ROOT/'requirements.txt').read_text()
    dev=(ROOT/'requirements-dev.txt').read_text()
    assert 'pytest' not in main
    assert 'pytest' in dev
    assert 'streamlit' in main and 'scikit-learn' in main


def test_application_entry_point_and_pages_parse():
    code=(ROOT/'app.py').read_text()
    tree=ast.parse(code)
    config_calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                  and n.func.attr=='set_page_config']
    assert len(config_calls)==1
    for file in list((ROOT/'screens').glob('*.py'))+list((ROOT/'components').glob('*.py')):
        ast.parse(file.read_text(),filename=str(file))


def test_navigation_is_separate_from_widget_keys():
    sidebar=(ROOT/'components/sidebar.py').read_text()
    assert 'on_click=state.navigate' in sidebar
    assert "key='page'" not in sidebar and "key='nav_page'" not in sidebar


def test_no_untrusted_joblib_uploads():
    code='\n'.join(f.read_text() for f in (ROOT/'screens').glob('*.py'))
    assert 'joblib.load(' not in code
    assert 'pickle.load(' not in code


def test_sample_assets_present():
    files=list((ROOT/'data/samples').glob('*.csv'))
    assert len(files)>=5
