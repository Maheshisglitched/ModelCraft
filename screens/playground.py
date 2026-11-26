"""Reproducible teaching experiments with independently rendered results."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from core import theme
from sklearn.datasets import make_moons,make_regression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score,mean_absolute_error
from components import charts


def render():
    st.markdown('<div class="studio-kicker">LEARN / INTERACTIVE CONCEPTS</div>',unsafe_allow_html=True)
    st.title('Concept Playground')
    st.caption('Small, repeatable experiments to understand what ML settings actually change.')
    concept=st.selectbox('Choose a concept',['K-Nearest Neighbors','Decision Tree & Overfitting',
                                               'Train-test split','Linear Regression'])
    if concept=='Train-test split':
        pct=st.slider('Test percentage',10,50,20,5)
        rows=np.arange(1,101)
        train,test=train_test_split(rows,test_size=pct/100,random_state=42)
        data=pd.DataFrame({'Row':rows,'Set':['Test' if r in set(test) else 'Train' for r in rows]})
        charts.render_plot(px.strip(data,x='Row',y='Set',color='Set',title='100 examples randomly split (seed 42)'))
        st.write(f'**{len(train)}** training rows and **{len(test)}** held-out rows.')
        theme.info('Changing test size changes how many examples are available for fitting versus final assessment. Training and testing must remain separate.')
        return
    if concept=='Linear Regression':
        noise=st.slider('Noise in the data',0,40,12)
        X,y=make_regression(n_samples=100,n_features=1,noise=noise,random_state=42)
        model=LinearRegression().fit(X,y)
        frame=pd.DataFrame({'Feature':X[:,0],'Target':y})
        grid=np.linspace(X.min(),X.max(),200)
        fig=px.scatter(frame,x='Feature',y='Target',title='The fitted straight line')
        fig.add_scatter(x=grid,y=model.predict(grid.reshape(-1,1)),mode='lines',name='Model')
        charts.render_plot(fig)
        st.write(f"Training MAE: {mean_absolute_error(y,model.predict(X)):.2f} (on illustrative training data)")
        st.caption('This is for visualization, not a measure of real-world generalization.')
        return
    X,y=make_moons(n_samples=240,noise=.27,random_state=42)
    xtrain,xtest,ytrain,ytest=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
    if concept=='K-Nearest Neighbors':
        k=st.slider('Number of neighbors (K)',1,35,5,2)
        model=KNeighborsClassifier(n_neighbors=k)
        theme.info('Low K can follow noise; high K can smooth away important local structure.')
    else:
        depth=st.slider('Maximum tree depth',1,15,3)
        model=DecisionTreeClassifier(max_depth=depth,random_state=42)
        theme.info('Deep trees can fit training samples closely but perform worse on new data.')
    model.fit(xtrain,ytrain)
    x1=np.linspace(X[:,0].min()-.3,X[:,0].max()+.3,85)
    x2=np.linspace(X[:,1].min()-.3,X[:,1].max()+.3,70)
    mesh=np.array(np.meshgrid(x1,x2)).reshape(2,-1).T
    classes=model.predict(mesh).reshape(len(x2),len(x1))
    import plotly.graph_objects as go
    fig=go.Figure()
    fig.add_trace(go.Contour(z=classes,x=x1,y=x2,showscale=False,opacity=.27,
                             colorscale=[[0,'#A5C9B4'],[1,'#7F92B3']],line=dict(width=0)))
    fig.add_trace(go.Scatter(x=X[:,0],y=X[:,1],mode='markers',marker=dict(color=y,colorscale='Viridis',size=6),
                             name='Examples'))
    fig.update_layout(title='Model decision regions (two illustrative features)')
    charts.render_plot(fig)
    a,b=st.columns(2)
    a.metric('Training accuracy',f'{accuracy_score(ytrain,model.predict(xtrain)):.1%}')
    b.metric('Test accuracy',f'{accuracy_score(ytest,model.predict(xtest)):.1%}')
    st.caption('Reproducible synthetic teaching dataset. The plot does not represent your own uploaded data.')
