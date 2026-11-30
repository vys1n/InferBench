import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

st.set_page_config(page_title='InferBench',layout='wide')
st.title('InferBench | CPU inference performance')
f=st.file_uploader('Upload benchmark results CSV',type='csv')

if f is None and not Path('results/results.csv').exists():
    st.info('Run benchmark.py first or upload its CSV output.'); st.stop()

df=pd.read_csv(f if f is not None else 'results/results.csv')

models=st.multiselect('Models',df.model.unique(),default=list(df.model.unique()))

df=df[df.model.isin(models)]

for test in ['prompt','generation']:
    d=df[df.test==test].sort_values('threads')
    st.subheader(test.title()+' throughput')
    st.plotly_chart(px.line(d,x='threads',y='tokens_per_second',color='model',markers=True,error_y='stddev_tps'),use_container_width=True)
    st.plotly_chart(px.bar(d,x='threads',y='mean_latency_ms',color='model',barmode='group'),use_container_width=True)

st.subheader('Resource consumption (whole run, not per phase)')

r=df.drop_duplicates(['model','threads'])

for metric in ['peak_run_rss_mib','mean_run_cpu_percent','run_wall_seconds']:
    st.plotly_chart(px.bar(r,x='threads',y=metric,color='model',barmode='group'),use_container_width=True)

st.dataframe(df)
