import streamlit as st


def render():
    st.markdown('<div class="studio-kicker">PREFERENCES / ABOUT</div>',unsafe_allow_html=True)
    st.title('Settings & About')
    st.write('**ModelCraft 3.3 · Studio Minimal**')
    st.caption('A beginner-friendly learning, training and deployment project for TECHNOTSAV.')
    st.markdown('**Experience mode**')
    st.write('Change Beginner / Advanced in the sidebar. Both modes share the same trained model and dataset in the active session.')
    st.markdown('**Appearance**')
    st.write('Select Light or Dark in the sidebar. Dataset and model state are not cleared by theme changes.')
    st.markdown('**Privacy and persistence**')
    st.write('Uploaded datasets, selected models and experiment history are held in the current Streamlit session. No account or shared database is used. A restart or session expiry may clear the work. Download reports before leaving.')
    st.markdown('**Model warnings**')
    st.write('The data-quality health score is a heuristic. Validation is measured on development folds; final test results are held out. Explanations do not show causation, and deployment requires manual publishing.')
    st.markdown('**Built-in help**')
    st.write('Use Learning Hub for definitions, Concept Playground for examples, and Help & Feedback for email support or feature suggestions.')
    st.caption('The developer can configure the email contact using MODELCRAFT_SUPPORT_EMAIL in Streamlit secrets or the server environment.')
