import streamlit as st
from core import theme
from core import state
from mlstudio import deployment,exports


def render():
    st.markdown('<div class="studio-kicker">DEPLOY / MODEL DELIVERY</div>',unsafe_allow_html=True)
    st.title('Export & Deploy')
    st.caption('Turn your trained model into a separate prediction app — without external APIs.')
    tm=state.selected_model()
    if tm is None:
        theme.info('No current model selected. Complete Build Model → Train first.')
        st.button('Go to builder',on_click=state.navigate,args=('Build Model',),type='primary')
        return
    theme.success(f"Model ready: {tm.algorithm} · target: {tm.config.target}")
    st.download_button('Download standalone prediction app (.zip)',
        data=deployment.deployable_app_zip(tm),file_name='ml_prediction_app.zip',
        mime='application/zip',type='primary',use_container_width=True)
    a,b=st.columns(2)
    a.download_button('Model bundle (.zip)',exports.model_bundle_zip(tm),'model_bundle.zip','application/zip',use_container_width=True)
    b.download_button('Evaluation report (.md)',exports.report_markdown(tm),'model_report.md','text/markdown',use_container_width=True)
    st.markdown('### How to publish the prediction app')
    for i,line in enumerate([
        'Download and extract the prediction ZIP.',
        'Open a terminal in the extracted folder and install its requirements.',
        'Run `python -m streamlit run app.py` and confirm test predictions.',
        'Upload the app files to a GitHub repository you control.',
        'Connect the repository to Streamlit Community Cloud and choose `app.py`.',
        'Verify the hosted app, privacy controls, predictions and resource usage.',
    ],start=1):
        st.markdown(f'**{i}.** {line}')
    theme.warning('This does not automatically publish anything. Deploy only models you are authorized to share. Saved joblib artifacts must never be loaded from untrusted sources.')
