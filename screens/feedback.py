"""Contact and suggestions. Email is sent only by a user's own email client."""
from __future__ import annotations
from html import escape
import streamlit as st
from core import theme, support


def _destination():
    try:
        return support.support_email(st.secrets)
    except Exception:  # Graceful handling when Streamlit secrets are not configured
        return support.support_email()


def render():
    st.markdown('<div class="studio-kicker">HELP / COMMUNITY FEEDBACK</div>', unsafe_allow_html=True)
    st.title('Help & Feedback')
    st.caption('Have a question or an idea to make ModelCraft easier to learn? Tell the project maintainer.')
    with st.expander('Common questions', expanded=False):
        st.markdown('**Where should I begin?** Start with Build Model in Beginner Mode, and use a built-in sample.')
        st.markdown('**Why does an algorithm rank lower?** Open the comparison in Step 5. These are heuristics, not accuracy predictions.')
        st.markdown('**Why did my work disappear?** Models and lesson progress currently live in your Streamlit session. Export results before leaving.')
        st.markdown('**Can ModelCraft publish my app automatically?** No. The Export page generates files and explains how to deploy them.')
    st.markdown('### Contact the developer')
    st.write('Suggest a new feature, report a confusing explanation, or ask a project-related question.')
    destination = _destination()
    if destination:
        st.caption(f'Support email: {destination}')
    else:
        theme.warning('The developer has not configured a support email yet. You can prepare and copy your feedback below, but email delivery is unavailable until they configure MODELCRAFT_SUPPORT_EMAIL.')
    with st.form('modelcraft_feedback_form', clear_on_submit=False):
        category = st.selectbox('What is your message about?', support.CATEGORIES, key='feedback_category')
        reply = st.text_input('Your email (optional, for a reply)', max_chars=254,
                              placeholder='you@example.com', key='feedback_reply')
        message = st.text_area('Describe your question or suggestion', max_chars=1500,
                               height=150, placeholder='What could ModelCraft explain or improve?',
                               key='feedback_message')
        submitted = st.form_submit_button('Prepare email', type='primary')
    if submitted:
        try:
            subject, body = support.draft_message(category, message, reply)
        except ValueError as exc:
            theme.error(str(exc))
        else:
            st.session_state['feedback_draft'] = (subject, body)
    if 'feedback_draft' in st.session_state:
        subject, body = st.session_state['feedback_draft']
        st.markdown('**Your draft**')
        st.code(f'Subject: {subject}\n\n{body}', language='text')
        if destination:
            gmail_url = support.gmail_compose_link(destination, subject, body)
            st.markdown(
                '<a class="modelcraft-contact-link" href="' + escape(gmail_url, quote=True) +
                '" target="_blank" rel="noopener noreferrer">Compose in Gmail ↗</a>',
                unsafe_allow_html=True,
            )
            url = support.mailto_link(destination, subject, body)
            st.markdown(
                '<a class="modelcraft-contact-link" href="' + escape(url, quote=True) +
                '">Open email app (Outlook or default) ↗</a>',
                unsafe_allow_html=True,
            )
            theme.info('Compose in Gmail opens Gmail directly in a new tab; the other link depends on your device’s email settings. Check the draft and press Send. ModelCraft does not send messages automatically.')
        else:
            st.caption('Copy the draft above for later. Ask the project owner to configure a support address.')
    st.divider()
    st.caption('Privacy: Do not include passwords, personal records, private datasets, or API keys. The draft stays in your active session, is not saved to a permanent database, and is not sent automatically; delivery requires your email client.')
