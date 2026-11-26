import streamlit as st
from core import navigation, state


def render(current):
    st.caption('MODEL-BUILDING WORKFLOW')
    # Streamlit button callbacks run before the next script execution, avoiding session widget locks.
    cols=st.columns(8,gap='small')
    for idx,(name, _) in enumerate(navigation.STEPS):
        allowed=state.is_step_allowed(idx)
        with cols[idx]:
            st.button(f'{idx+1}. {name}',key=f'stepper_{idx}',
                      disabled=not allowed, use_container_width=True,
                      type='primary' if idx==current else 'secondary',
                      on_click=state.go_step,args=(idx,))


def footer(index, next_allowed=False):
    c1,c2=st.columns([1,1])
    with c1:
        if index>0:
            st.button('← Previous step',key=f'previous_{index}',on_click=state.go_step,args=(index-1,))
    with c2:
        if index<7:
            st.button('Continue →',key=f'continue_{index}',type='primary',
                      disabled=not next_allowed or not state.is_step_allowed(index+1),
                      on_click=state.go_step,args=(index+1,))
