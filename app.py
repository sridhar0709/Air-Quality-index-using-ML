import pandas as pd
import streamlit as st
from model import sample,evaluate
st.set_page_config(page_title="Air quality lab",layout="wide")
st.title("Air quality model lab")
st.write("How well do pollutant measurements explain a recorded index? Compare a random forest with the training median on the last 20% of rows.")
st.info("Synthetic demonstration by default. This estimates a supplied target from same-row readings. It cannot issue public air quality or health alerts.")
st.sidebar.download_button("Download sample CSV",sample().to_csv(index=False),"example.csv")
f=st.sidebar.file_uploader("Optional labelled CSV, oldest rows first",type="csv")
try:
    data=pd.read_csv(f,nrows=50001) if f else sample()
    result,(mae,base),importance=evaluate(data)
except (ValueError,UnicodeError) as exc:
    st.error(str(exc))
    st.stop()
st.caption("Uploaded data" if f else "Synthetic data • 500 observations")
a,b,c=st.columns(3)
a.metric("Held-out rows",len(result))
b.metric("Model MAE",f"{mae:.2f}")
c.metric("Median MAE",f"{base:.2f}")
st.subheader("Observed and estimated index")
st.line_chart(result)
st.subheader("Model feature importance")
st.caption("Relative split importance measures model reliance. It does not establish causation.")
st.bar_chart(importance.sort_values(ascending=False))
st.download_button("Download holdout predictions",result.to_csv(index=False),"holdout.csv")
