import streamlit as st
from core import theme
from core import state, navigation
from mlstudio.data_manager import SAMPLES


def render():
    st.markdown('<div class="studio-kicker">MODELCRAFT 3.2 / STUDIO MINIMAL</div>', unsafe_allow_html=True)
    st.title('Learn, build and understand machine learning')
    st.write('A practical no-code workspace for your first model or a complete model comparison.')
    st.markdown('<div class="studio-soft">Start with a sample dataset, or bring your own data. Follow eight steps from upload to a standalone prediction app.</div>', unsafe_allow_html=True)
    left,right=st.columns([2,1],gap='large')
    with left:
        st.subheader('Your model-building journey')
        for idx,(title,desc) in enumerate(navigation.STEPS):
            cc1,cc2=st.columns([5,1])
            cc1.markdown(f'**{idx+1:02d}. {title}**  \n{desc}')
            cc2.button('Open',key=f'home_step_{idx}',disabled=not state.is_step_allowed(idx),
                       on_click=state.go_step,args=(idx,))
        st.button('Start / Continue guided builder →',type='primary',use_container_width=True,
                  on_click=state.go_step,args=(st.session_state['step'],))
    with right:
        ds=st.session_state['dataset']
        st.subheader('Current workspace')
        if ds:
            st.metric('Dataset rows',f"{len(ds['df']):,}")
            st.metric('Columns',len(ds['df'].columns))
            st.metric('Current models',len(state.active_models()))
            st.caption(ds['name'])
        else:
            theme.info('No dataset yet. Start with the built-in Iris Flowers sample to learn classification.')
            if st.button('Open sample dataset',use_container_width=True):
                from mlstudio.data_manager import load_sample
                state.set_dataset('Iris Flowers',load_sample('Iris Flowers'))
                state.navigate('Build Model')
                st.rerun()
        st.divider()
        st.markdown('**Learn while you build**')
        st.caption('Beginner Mode explains each step and recommends defaults. Advanced Mode supports multiple models and controlled tuning.')
        st.button('Open Learning Hub',on_click=state.navigate,args=('Learning Hub',),use_container_width=True)
