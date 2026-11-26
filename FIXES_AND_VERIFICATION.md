# ModelCraft 3.1 — fixes and verification

**Base:** Latest ModelCraft 3.0 Navigation Fix, preserving the original modular ML engine and `screens/` navigation scheme.

## Fixes included

1. **First layered ModelCraft logo**: original asset bundled at `assets/modelcraft_layered_original.png`; compact emblem `assets/modelcraft_icon.png` in the sidebar and browser tab. The text wordmark uses theme-adaptive HTML instead of dark text baked into an image.
2. **Dark theme low contrast**: explicit button/input/file uploader/tab CSS. Learning callouts use a neutral theme-aware panel rather than a default light-blue `st.info` box.
3. **Theme persistence during navigation**: independent `theme` preference and `theme_control` widget, synchronized through a callback, preserved from prior fix.
4. **Blank page on navigating**: keep internal pages in `screens/` (not Streamlit's reserved `pages/`) and use callback-based custom navigation.
5. **Branding**: replaces legacy ML Studio Pro product text with ModelCraft throughout the UI and setup guidance.
6. **Dependencies**: runtime requirements remain separate from pytest; there is no need to reinstall existing packages when replacing a working install.

## Tests and limitations

`python -m pytest -q` runs the ML and mock-UI regression suite, including the new contrast/branding assertions. This environment does **not** have Streamlit installed, and installation cannot reach the package index; therefore an actual interactive browser test cannot be claimed. Please use the local steps in README and test each route under Light and Dark.

**Browser acceptance walkthrough:** Home → Build Model → select Iris Flowers → Explore → Data Quality → Prepare → Train → Evaluate → Predict → Export & Deploy. Switch Light → Dark and navigate between all seven sidebar pages; confirm labels, option controls, uploaded filename, success/warning/info panels and charts remain readable. Test the first sidebar logo at narrow sidebar widths and on both themes.

**Avoid mixed versions:** stop existing Streamlit processes and open the root URL `/`, not `/playground`. A browser tab titled ML Studio Pro means you may be connected to an older server or stale session; start the new project explicitly on port 8502 if necessary.
