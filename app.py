import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="ExamGuard AI", layout="wide")

st.title("ExamGuard AI")
st.subheader("Keystroke Dynamics Analysis")

@st.cache_data
def evaluate_model():
    df = pd.read_csv("DSL-StrongPasswordData.csv")

    X = df.drop(columns=["subject", "sessionIndex", "rep"])
    y = df["subject"]

    train = df["sessionIndex"] <= 6
    test = df["sessionIndex"] > 6

    model = RandomForestClassifier(
        n_estimators=100, random_state=42
    )

    model.fit(X[train], y[train])
    predictions = model.predict(X[test])

    accuracy = accuracy_score(y[test], predictions)

    return df, accuracy

df, accuracy = evaluate_model()

a, b, c = st.columns(3)

a.metric("Total Records", len(df))
b.metric("Total Users", df["subject"].nunique())
c.metric("Accuracy", f"{accuracy*100:.2f}%")

st.header("Dataset Preview")
st.dataframe(df.head(10))

st.header("Model Performance")

st.image("accuracy.png")