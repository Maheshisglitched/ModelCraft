# ModelCraft 3.2 — Notice Contrast Fix

## What was wrong
On Windows, in Dark Mode Streamlit's built-in `st.success`, `st.warning`, and `st.info` alerts remained pale while the global CSS forced a light foreground. Users had to highlight text to see it.

## Fix
- Replaced affected application notices with explicit `.modelcraft-notice` panels using ModelCraft's Light and Dark palette.
- Notice content is HTML-escaped to avoid interpreting dataset names or warning text as markup.
- Each variant uses accessible contrast, meaningful labels, and is independent of Streamlit's internal alert DOM.
- Retained the original layered icon, working screens/ directory, and current ML workflow.

## Install without reinstalling dependencies
1. Stop the existing Streamlit server with Ctrl+C.
2. Extract this ZIP to a **new** folder.
3. Open the extracted folder in VS Code.
4. Run `python -m streamlit run app.py --server.port 8504`.
5. Open http://localhost:8504 and verify the Export & Deploy page in Dark Mode with a trained sample model.

**Note**: Actual browser validation on your Windows machine is still required; automated tests are not a substitute for that check.
