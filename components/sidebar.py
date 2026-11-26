"""Permanent navigation is button-driven to avoid StreamlitWidgetAlreadyInstantiatedError."""
import streamlit as st
from pathlib import Path
from core import state, navigation

ICONS={
 'Home':'house','Build Model':'workflow','Learning Hub':'book-open',
 'Concept Playground':'flask-conical','Experiments':'chart-no-axes-column',
 'Export & Deploy':'rocket','Settings':'settings','Help & Feedback':'life-buoy',
}


def _change_theme():
    """Persist preference independently from the theme selector widget."""
    st.session_state['theme'] = st.session_state['theme_control']


def render():
    with st.sidebar:
        brand_icon = Path(__file__).resolve().parents[1] / 'assets' / 'modelcraft_icon.png'
        icon_col, name_col = st.columns([1, 4], gap='small', vertical_alignment='center')
        with icon_col:
            st.image(str(brand_icon), width=44)
        with name_col:
            st.markdown('<div class="modelcraft-name">ModelCraft</div>'
                        '<div class="modelcraft-subtitle">Learn · Build · Deploy</div>',
                        unsafe_allow_html=True)
        st.divider()
        st.radio('Experience', ['Beginner','Advanced'],key='mode',horizontal=True,
                 help='Beginner guides one model. Advanced enables comparison and tuning.')
        st.caption('Guided help' if st.session_state['mode']=='Beginner' else 'Full model controls')
        st.divider()
        st.caption('WORKSPACE')
        for page in navigation.PAGES:
            st.button(('●  ' if st.session_state['page']==page else '   ')+page,
                      key='nav_'+page.replace(' ','_'),use_container_width=True,
                      type='primary' if st.session_state['page']==page else 'secondary',
                      on_click=state.navigate,args=(page,))
        st.divider()
        # Keep the preference key independent of Streamlit's widget lifecycle.
        preferred = st.session_state.get('theme', 'Light')
        if preferred not in ('Light', 'Dark'):
            preferred = 'Light'
            st.session_state['theme'] = preferred
        if st.session_state.get('theme_control') != preferred:
            st.session_state['theme_control'] = preferred
        st.radio('Appearance', ['Light', 'Dark'], key='theme_control',
                 horizontal=True, on_change=_change_theme)
        ds=st.session_state.get('dataset')
        st.caption('ACTIVE DATASET')
        if ds:
            st.markdown('**'+ds['name']+'**')
            st.caption(f"{len(ds['df']):,} rows · {len(ds['df'].columns)} columns")
        else:
            st.caption('No dataset loaded')
        st.caption(f"{len(state.active_models())} trained model(s) in this workflow")
