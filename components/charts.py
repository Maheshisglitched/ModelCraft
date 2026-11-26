import pandas as pd
import plotly.express as px
import streamlit as st
from core.theme import chart_layout
from core import theme


def render_plot(fig, key=None):
    fig.update_layout(**chart_layout(st.session_state['theme']))
    fig.update_layout(colorway=['#448F69','#7D8FB2','#B09E71','#88A8A8','#A07989'])
    st.plotly_chart(fig,use_container_width=True,key=key)


def distribution(df, column):
    s=df[column].dropna()
    if not len(s):
        theme.info('No non-missing values to visualize.')
    elif pd.api.types.is_numeric_dtype(s) and s.nunique()>12:
        render_plot(px.histogram(df,x=column,nbins=28,title=f'{column} distribution'))
    else:
        counts=s.astype(str).value_counts().head(15).rename_axis(column).reset_index(name='Count')
        render_plot(px.bar(counts,x=column,y='Count',title=f'Top values in {column}'))
