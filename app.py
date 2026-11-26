"""ModelCraft 3.3 — Studio Minimal | launch: python -m streamlit run app.py"""
import logging
from pathlib import Path
from PIL import Image
import streamlit as st

st.set_page_config(page_title='ModelCraft — Learn · Build · Deploy',
    page_icon=Image.open(Path(__file__).parent / 'assets' / 'modelcraft_icon.png'),
    layout='wide', initial_sidebar_state='expanded')

from core import state,theme,navigation  # noqa: E402
from components import sidebar  # noqa: E402
from screens import home,builder,learning,playground,experiments,deploy,feedback,settings  # noqa: E402

ROUTES={
    'Home':home.render,
    'Build Model':builder.render,
    'Learning Hub':learning.render,
    'Concept Playground':playground.render,
    'Experiments':experiments.render,
    'Export & Deploy':deploy.render,
    'Settings':settings.render,
    'Help & Feedback':feedback.render,
}


def main():
    state.init()
    theme.apply_theme(st.session_state['theme'])
    sidebar.render()
    current=st.session_state.get('page','Home')
    if current not in ROUTES:
        current='Home'
    try:
        ROUTES[current]()
    except Exception as exc:
        # An unexpected error is logged for development while users see a useful recovery action.
        logging.exception('Uncaught ModelCraft page exception: %s', current)
        theme.error('This page encountered an unexpected error. Check the terminal logs for details; your current session data was not intentionally cleared.')
        st.button('Return Home',on_click=state.navigate,args=('Home',))
    st.divider()
    st.caption('ModelCraft 3.3 · Learn → Build → Evaluate → Deploy · Models are educational decision aids, not guarantees.')


if __name__=='__main__':
    main()
