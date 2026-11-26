# ModelCraft navigation fix

## Cause
Streamlit automatically discovers the folder named `pages/` and treats each file as an independent page. This project already uses its own route controller in `app.py` and imports those files as view modules. On native routes such as `/playground`, Streamlit executes the module directly and its `render()` function is not called, resulting in an empty screen.

## Changes
- Renamed `pages/` to `screens/`.
- Changed `app.py` imports to `from screens import ...`.
- Updated references in tests and README.
- Added test verifying that `pages/` does not exist in the release.
- Kept prior Light/Dark theme fix intact.

## Installing without reinstalling packages
1. Stop Streamlit (Ctrl+C).
2. In your existing project folder, rename `pages` to `screens`.
3. In `app.py`, replace `from pages import home,builder,learning,playground,experiments,deploy,settings` with `from screens import home,builder,learning,playground,experiments,deploy,settings`.
4. Restart with `python -m streamlit run app.py`.
5. Open the root address `/` rather than `/playground` (for example `http://localhost:8501/`).

If the old native navigation continues to appear, verify the app is running from the updated folder and restart the running Streamlit process.
