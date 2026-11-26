"""Offline lessons and knowledge checks. No LLM API or external services."""
import streamlit as st
from core import theme
from mlstudio import learning


def render():
    st.markdown('<div class="studio-kicker">LEARN / MACHINE LEARNING BASICS</div>',unsafe_allow_html=True)
    st.title('Learning Hub')
    st.caption('Short lessons, clear examples and practice questions for people new to machine learning.')
    content=learning.lessons()
    st.metric('Lessons available',len(content))
    scores=st.session_state['lesson_scores']
    st.progress(sum(1 for l in content if l['id'] in scores)/len(content))
    labels=[x['title'] for x in content]
    choice=st.selectbox('Choose a lesson',labels)
    lesson=next(x for x in content if x['title']==choice)
    st.subheader(lesson['title'])
    theme.info('Learning goal: '+lesson['goal'])
    for section in lesson['sections']:
        st.markdown('#### '+section['heading'])
        st.write(section['body'])
    st.divider()
    st.markdown('### Knowledge check')
    with st.form('quiz_'+lesson['id']):
        answers=[]
        for n,question in enumerate(lesson['quiz']):
            st.write(f"**{n+1}. {question['prompt']}**")
            answers.append(st.radio('Choose an answer',question['options'],index=None,
                                    key=f"answer_{lesson['id']}_{n}"))
        submitted=st.form_submit_button('Check answers',type='primary')
    if submitted:
        if any(answer is None for answer in answers):
            theme.warning('Answer every question before grading.')
        else:
            count,total,correct=learning.grade(lesson['id'],answers)
            scores[lesson['id']]={'score':count,'total':total}
            theme.success(f'You got {count} out of {total} correct.')
            for q,valid in zip(lesson['quiz'],correct):
                st.markdown(('✓ ' if valid else '• ')+q['explanation'])
    st.divider()
    with st.expander('ML Glossary — short explanations'):
        for term,definition in learning.GLOSSARY.items():
            st.markdown(f'**{term}:** {definition}')
    st.caption('Progress is kept in the current browser session. Export it manually if needed; no user account is required.')
    st.caption('Have an idea for clearer explanations? Open Help & Feedback in the sidebar.')
