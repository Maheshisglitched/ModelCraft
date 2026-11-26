# Theme and sidebar fix

Fixes applied:
- Secondary sidebar buttons now use readable colors in both themes.
- Theme preference stored separately from its radio widget key, so navigation reruns keep it.
- Theme CSS applied before sidebar renders.

To update an existing installation: stop Streamlit, replace `app.py`, `core/theme.py`, `components/sidebar.py` with the versions in this ZIP, then restart `python -m streamlit run app.py`. No dependency reinstall is required.

Automated tests passed. Real Streamlit browser styling and behavior require verification in your environment.
