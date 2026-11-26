from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parents[1]

def test_streamlit_does_not_auto_discover_internal_screens():
    assert not (ROOT / "pages").exists(), "Streamlit auto-loads pages/ as native multipage apps"
    assert (ROOT / "screens" / "playground.py").exists()
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "from screens import" in app
    assert "from pages import" not in app
    ast.parse(app)

def test_all_internal_screens_export_render():
    for name in ("home", "builder", "learning", "playground", "experiments", "deploy", "settings"):
        tree = ast.parse((ROOT / "screens" / f"{name}.py").read_text(encoding="utf-8"))
        assert any(isinstance(n,ast.FunctionDef) and n.name=="render" for n in tree.body), name
