import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Placement Predictor", layout="wide")

st.title("🎯 Smart Placement Predictor + Skill Advisor")

# Load dataset
df = pd.read_csv("placement.csv")

# Model
X = df[["CGPA","DSA","Projects","Internship","Communication","Certifications"]]
y = df["Placed"]

model = LogisticRegression()
model.fit(X, y)

# Sidebar input
st.sidebar.header("Enter Your Profile")

cgpa = st.sidebar.slider("CGPA", 5.0, 10.0)
dsa = st.sidebar.slider("DSA Score", 0, 100)
projects = st.sidebar.slider("Projects", 0, 5)
intern = st.sidebar.slider("Internship (0/1)", 0, 1)
comm = st.sidebar.slider("Communication", 0, 100)
cert = st.sidebar.slider("Certifications", 0, 5)

# Prediction
pred = model.predict([[cgpa,dsa,projects,intern,comm,cert]])

# Result
st.subheader("📊 Result")

if pred[0] == 1:
    st.success("🎉 High Chance of Placement")
else:
    st.error("⚠️ Low Chance of Placement")

# 🔥 Skill Suggestions (KEY FEATURE)
st.subheader("💡 Skill Suggestions")

if dsa < 70:
    st.write("👉 Improve Data Structures & Algorithms")

if projects < 3:
    st.write("👉 Build more real-world projects")

if intern == 0:
    st.write("👉 Try to get at least one internship")

if comm < 75:
    st.write("👉 Improve communication skills")

if cert < 2:
    st.write("👉 Complete certifications (NPTEL, Coursera)")