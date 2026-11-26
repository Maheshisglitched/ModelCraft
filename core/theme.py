"""Two complete design palettes: Studio Minimal light and dark."""

PALETTES = {
 'Light': dict(bg='#F7F7F3', panel='#FFFFFF', sidebar='#F3F4EF', text='#20312A', muted='#607069',
               border='#DFE6DE', accent='#296B4D', accent_hover='#1E5A3F', subtle='#E9F2EB', button_text='#FFFFFF'),
 'Dark': dict(bg='#151B19', panel='#202924', sidebar='#19221D', text='#EDF4EF', muted='#B1C1B5',
              border='#354239', accent='#83BA97', accent_hover='#A4CFB2', subtle='#293D30', button_text='#112218'),
}


# Keep message foreground/background coherent even with a Streamlit version that
# renders its built-in notices on light backgrounds. This avoids relying on its DOM.
NOTICE_PALETTES = {
    'Light': {
        'info': ('#EAF2F5', '#507B93'),
        'success': ('#E9F3EC', '#367A51'),
        'warning': ('#FFF2DA', '#906019'),
        'error': ('#FCE9E8', '#AF4E48'),
    },
    'Dark': {
        'info': ('#233741', '#81B0C3'),
        'success': ('#233D30', '#8ACAA4'),
        'warning': ('#403321', '#E4BC72'),
        'error': ('#422B2D', '#EAA6AA'),
    },
}


def notice(message, level='info'):
    """Render an escaped, accessible, theme-safe message without native st.alert."""
    import streamlit as st
    from html import escape
    if level not in ('info', 'success', 'warning', 'error'):
        raise ValueError('Unsupported notice level')
    # Escape untrusted dataset errors, file names, and warnings before HTML render.
    message_html = escape(str(message)).replace('\n', '<br>')
    labels = {'info': 'Info', 'success': 'Ready', 'warning': 'Notice', 'error': 'Error'}
    role = 'alert' if level in ('warning', 'error') else 'status'
    st.markdown(
        f'<div class="modelcraft-notice modelcraft-notice--{level}" role="{role}">'
        f'<span class="modelcraft-notice__label">{labels[level]}</span>'
        f'<span class="modelcraft-notice__message">{message_html}</span></div>',
        unsafe_allow_html=True,
    )


def info(message):
    notice(message, 'info')


def success(message):
    notice(message, 'success')


def warning(message):
    notice(message, 'warning')


def error(message):
    notice(message, 'error')


def palette(theme):
    return PALETTES.get(theme, PALETTES['Light'])


def apply_theme(theme):
    import streamlit as st
    p=palette(theme)
    st.markdown('''<style>
    :root {--studio-bg:BG;--studio-panel:PANEL;--studio-sidebar:SIDEBAR;--studio-text:TEXT;
      --studio-muted:MUTED;--studio-border:BORDER;--studio-accent:ACCENT;--studio-soft:SOFT}
    .stApp, [data-testid="stAppViewContainer"] {background:BG!important;color:TEXT!important}
    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {background:SIDEBAR!important}
    [data-testid="stHeader"] {background:BG!important}
    [data-testid="stSidebar"] {color:TEXT!important}
    h1,h2,h3,h4,h5,h6,p,li,[data-testid="stMetricLabel"],[data-testid="stMetricValue"],
    [data-testid="stMarkdownContainer"] {color:TEXT}
    [data-testid="stCaptionContainer"], .stCaption {color:MUTED!important}
    .studio-card {border:1px solid BORDER;border-radius:12px;background:PANEL;padding:18px 20px;margin:12px 0}
    .studio-hero {border:1px solid BORDER;border-radius:14px;background:PANEL;padding:24px 28px;margin:10px 0 22px}
    .studio-soft {background:SOFT;border-radius:9px;padding:10px 14px;margin:10px 0;color:TEXT}
    .studio-kicker {color:ACCENT!important;font-size:.76rem;letter-spacing:.09em;text-transform:uppercase;font-weight:700}
    .studio-muted {color:MUTED!important}
    .studio-tag {display:inline-block;background:SOFT;border:1px solid BORDER;padding:3px 9px;
       border-radius:100px;color:TEXT;font-size:.77rem;margin:3px 6px 3px 0}
    .studio-grid {display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}
    .studio-tile {flex:1;min-width:145px;background:PANEL;border:1px solid BORDER;border-radius:11px;padding:15px}
    .studio-tile b {display:block;font-size:1.35rem;color:TEXT}
    .studio-tile small {color:MUTED}
    /* Brand icon and text live side by side, using the uploaded first layered logo. */
    .modelcraft-name {font-size:1.12rem;font-weight:750;letter-spacing:-.035em;
       line-height:1.18;color:TEXT!important;white-space:nowrap}
    .modelcraft-subtitle {font-size:.67rem;letter-spacing:.015em;
       color:MUTED!important;margin-top:2px;white-space:nowrap}
    a.modelcraft-contact-link {display:inline-block;padding:11px 15px;margin:8px 0 14px;
       color:BUTTON_TEXT!important;background:ACCENT!important;border:1px solid ACCENT;
       border-radius:9px;text-decoration:none!important;font-weight:650;}
    a.modelcraft-contact-link:hover {opacity:.88;text-decoration:underline!important}
    a.modelcraft-contact-link:focus-visible {outline:3px solid ACCENT;outline-offset:3px}
    .modelcraft-learning-tip {background:SOFT!important;color:TEXT!important;
       border:1px solid BORDER;border-left:3px solid ACCENT;border-radius:9px;
       padding:12px 16px;margin:10px 0 16px}
    .modelcraft-learning-tip strong {font-size:.73rem;letter-spacing:.05em;
       font-weight:750;color:TEXT!important}
    .modelcraft-learning-tip p {margin:6px 0 0;color:TEXT!important;line-height:1.48}
    /* Native alerts do not reliably inherit our theme across Streamlit versions.
       ModelCraft notices are explicit, palette-controlled HTML components. */
    .modelcraft-notice {
       display:flex; align-items:flex-start; gap:12px;
       padding:14px 16px; margin:10px 0 14px; border-radius:9px;
       border:1px solid BORDER; border-left-width:4px;
       color:TEXT!important; line-height:1.52;
       font-size:.92rem; box-sizing:border-box;
    }
    .modelcraft-notice__label {flex:0 0 auto; margin-top:1px;
       color:inherit!important; font-weight:750; font-size:.78rem;
       letter-spacing:.005em; white-space:nowrap;
    }
    .modelcraft-notice__message {color:inherit!important;flex:1;overflow-wrap:anywhere;}
    .modelcraft-notice--info {background:INFO_SURFACE!important;border-left-color:INFO_BORDER!important;}
    .modelcraft-notice--success {background:SUCCESS_SURFACE!important;border-left-color:SUCCESS_BORDER!important;}
    .modelcraft-notice--warning {background:WARNING_SURFACE!important;border-left-color:WARNING_BORDER!important;}
    .modelcraft-notice--error {background:ERROR_SURFACE!important;border-left-color:ERROR_BORDER!important;}
    .modelcraft-notice *, .modelcraft-notice__message * {color:TEXT!important;}
    /* Also style any native notices introduced later as a best-effort fallback. */
    [data-testid="stAlert"], div[data-baseweb="notification"] {
       background:SOFT!important; color:TEXT!important;
       border:1px solid BORDER!important;
    }
    [data-testid="stAlert"] *, div[data-baseweb="notification"] * {
       color:TEXT!important;
       -webkit-text-fill-color:TEXT!important;
    }
    /* Keep file uploads, selectboxes, text inputs, tabs and buttons legible in Dark. */
    [data-testid="stFileUploader"], [data-testid="stFileUploader"] section,
    [data-testid="stFileUploaderDropzone"] {background:PANEL!important;color:TEXT!important;
       border-color:BORDER!important}
    [data-testid="stFileUploader"] p,[data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small {color:TEXT!important}
    [data-testid="stFileUploader"] button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-minimal"] {background:PANEL!important;color:TEXT!important;
       border:1px solid BORDER!important}
    [data-testid="stFileUploader"] button *, [data-testid="stBaseButton-minimal"] * {
       color:TEXT!important}
    [data-baseweb="select"] > div,[data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div,[data-baseweb="base-input"] {
       background:PANEL!important;color:TEXT!important;border-color:BORDER!important}
    [data-baseweb="select"] input,[data-baseweb="select"] span,
    [data-baseweb="select"] svg,[data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {color:TEXT!important}
    [data-baseweb="popover"] [role="option"], [role="listbox"] [role="option"] {
       color:TEXT!important;background:PANEL!important}
    [data-testid="stWidgetLabel"] *,[data-testid="stRadio"] label *,
    [data-testid="stCheckbox"] label * {color:TEXT!important}
    .stTabs [data-baseweb="tab"] {color:TEXT!important}
    .stTabs [data-baseweb="tab"][aria-selected="true"] {color:ACCENT!important}
    [data-testid="stTable"] table,[data-testid="stDataFrame"] {color:TEXT!important}
    /* Dark mode must never turn button labels into pale-on-pale text. */
    .stButton button:focus-visible,.stDownloadButton button:focus-visible {
       outline:2px solid ACCENT!important;outline-offset:2px}
    .stButton button, .stDownloadButton button {border-radius:9px!important;min-height:2.5rem;
       border-color:BORDER!important;box-shadow:none!important}
    /* Explicitly style BOTH button variants: the underlying Streamlit light theme
       otherwise leaves secondary buttons nearly white in the dark palette. */
    .stButton button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
       background:PANEL!important; color:TEXT!important;
       border:1px solid BORDER!important;
    }
    .stButton button[kind="secondary"] *, [data-testid="stBaseButton-secondary"] * {
       color:TEXT!important;
    }
    .stButton button[kind="primary"], [data-testid="stBaseButton-primary"] {
       background:ACCENT!important;color:BUTTON_TEXT!important;border-color:ACCENT!important
    }
    .stButton button[kind="primary"] *, [data-testid="stBaseButton-primary"] * {
       color:BUTTON_TEXT!important;
    }
    .stButton button:disabled {opacity:.55!important;cursor:not-allowed!important}
    [data-testid="stSidebar"] [role="radiogroup"] label {color:TEXT!important}
    [data-testid="stSidebar"] [role="radiogroup"] label * {color:TEXT!important}
    [data-testid="stFileUploader"], [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
       border-radius:10px}
    [data-testid="stForm"] {background:PANEL!important;border:1px solid BORDER!important;border-radius:12px!important}
    [data-testid="stMetric"] {background:PANEL!important;border:1px solid BORDER!important;border-radius:10px;padding:14px}
    [data-baseweb="select"] > div, [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {background:PANEL!important;color:TEXT!important;border-color:BORDER!important}
    [data-baseweb="select"] input, [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea, [data-baseweb="select"] span {
       color:TEXT!important;background:transparent!important}
    [data-baseweb="popover"] > div, [role="listbox"] {background:PANEL!important;color:TEXT!important}
    [data-baseweb="popover"] *,[role="listbox"] * {color:TEXT!important}
    [data-testid="stFileUploader"] section {background:PANEL!important;border-color:BORDER!important}
    [data-testid="stDataFrame"] {border:1px solid BORDER!important}
    .stTabs [data-baseweb="tab-highlight"] {background:ACCENT!important}
    /* MODELCRAFT FORM CONTRAST: the Streamlit base config is Light even when
       ModelCraft's own dark preference is selected. Nested BaseWeb elements and
       Chrome autofill otherwise keep pale inputs inside dark panels.
       Scope feedback fields with stable user-defined widget keys, and use
       st* widget types as a fallback for inputs elsewhere in the app. */
    .st-key-feedback_category [data-baseweb="select"] > div,
    .st-key-feedback_category [role="combobox"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    .st-key-feedback_reply [data-baseweb="input"],
    .st-key-feedback_reply [data-baseweb="base-input"],
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="base-input"],
    .st-key-feedback_message [data-baseweb="textarea"],
    .st-key-feedback_message [data-baseweb="base-input"],
    [data-testid="stTextArea"] [data-baseweb="textarea"],
    [data-testid="stTextArea"] [data-baseweb="base-input"] {
       background-color:PANEL!important;
       border-color:BORDER!important;
       color:TEXT!important;
       -webkit-text-fill-color:TEXT!important;
    }
    /* Text fields themselves must inherit the matching panel and ink. */
    .st-key-feedback_reply input, .st-key-feedback_message textarea,
    [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] input {
       background-color:PANEL!important;
       color:TEXT!important;
       -webkit-text-fill-color:TEXT!important;
       caret-color:TEXT!important;
    }
    /* The light-blue Chrome autofill overlay requires an inset shadow, not
       merely background-color. This works with both Light and Dark palettes. */
    .st-key-feedback_reply input:-webkit-autofill,
    [data-testid="stTextInput"] input:-webkit-autofill,
    [data-testid="stTextArea"] textarea:-webkit-autofill {
       -webkit-box-shadow:0 0 0 1000px PANEL inset!important;
       box-shadow:0 0 0 1000px PANEL inset!important;
       -webkit-text-fill-color:TEXT!important;
       caret-color:TEXT!important;
    }
    .st-key-feedback_reply input::placeholder,
    .st-key-feedback_message textarea::placeholder,
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
       color:MUTED!important;
       -webkit-text-fill-color:MUTED!important;
       opacity:1!important;
    }
    .st-key-feedback_reply input::selection,
    .st-key-feedback_message textarea::selection,
    [data-testid="stTextInput"] input::selection,
    [data-testid="stTextArea"] textarea::selection {
       background:ACCENT!important;color:BUTTON_TEXT!important;
       -webkit-text-fill-color:BUTTON_TEXT!important;
    }
    .st-key-feedback_category [data-baseweb="select"] svg,
    [data-testid="stSelectbox"] [data-baseweb="select"] svg {
       color:TEXT!important;fill:TEXT!important;
    }
    [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="popover"] [role="option"],
    [data-baseweb="menu"] [role="option"] {
       background-color:PANEL!important;color:TEXT!important;
    }
    hr {border-color:BORDER!important}
    </style>'''.replace('BG',p['bg']).replace('PANEL',p['panel'])
        .replace('SIDEBAR',p['sidebar']).replace('BUTTON_TEXT',p['button_text'])
        .replace('TEXT',p['text'])
        .replace('INFO_SURFACE',NOTICE_PALETTES[theme]['info'][0])
        .replace('INFO_BORDER',NOTICE_PALETTES[theme]['info'][1])
        .replace('SUCCESS_SURFACE',NOTICE_PALETTES[theme]['success'][0])
        .replace('SUCCESS_BORDER',NOTICE_PALETTES[theme]['success'][1])
        .replace('WARNING_SURFACE',NOTICE_PALETTES[theme]['warning'][0])
        .replace('WARNING_BORDER',NOTICE_PALETTES[theme]['warning'][1])
        .replace('ERROR_SURFACE',NOTICE_PALETTES[theme]['error'][0])
        .replace('ERROR_BORDER',NOTICE_PALETTES[theme]['error'][1])
        .replace('MUTED',p['muted']).replace('BORDER',p['border'])
        .replace('ACCENT',p['accent']).replace('SOFT',p['subtle']), unsafe_allow_html=True)


def chart_layout(theme):
    p=palette(theme)
    return dict(template='plotly_dark' if theme=='Dark' else 'plotly_white',
                paper_bgcolor=p['panel'],plot_bgcolor=p['panel'],
                font=dict(color=p['text'],family='Arial, sans-serif'),
                margin=dict(l=35,r=15,t=30,b=35))
