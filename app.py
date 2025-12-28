import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import io
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Student Performance Analytics", layout="wide")

st.title("📊 Student Performance Analytics Dashboard")

# ---- UPLOAD FILE ----
if 'df' not in st.session_state or st.session_state.df is None:
    uploaded_file = st.file_uploader("Upload student-mat.csv", type="csv")
    if uploaded_file:
        df = pd.read_csv(uploaded_file, delimiter=";")
        #FIX: Convert categorical columns to numeric if necessary
        df['school'] = df['school'].map({'GP': 0, 'MS': 1})
        st.session_state.df = df
        st.rerun()  # Refresh to show the loaded state
else:
    st.success("✅ Data loaded successfully! Use the filters and tabs below to explore the analytics.")
    df = st.session_state.df

if 'df' in st.session_state and st.session_state.df is not None:

    # ---- SIDEBAR FILTERS ----
    st.sidebar.header("Filter Options")
    gender_filter = st.sidebar.multiselect("Select Gender", df["sex"].unique(), default=df["sex"].unique())
    parent_filter = st.sidebar.multiselect("Parent Education (Fedu)", df["Fedu"].unique(), default=df["Fedu"].unique())
    study_filter = st.sidebar.slider("Study Time (hours)", int(df["studytime"].min()), int(df["studytime"].max()), 
                                    (int(df["studytime"].min()), int(df["studytime"].max())))

    age_filter = st.sidebar.slider("Age", int(df["age"].min()), int(df["age"].max()), (int(df["age"].min()), int(df["age"].max())))

    address_filter = st.sidebar.multiselect("Address", df["address"].unique(), default=df["address"].unique())

    df_filtered = df[
        (df["sex"].isin(gender_filter)) &
        (df["Fedu"].isin(parent_filter)) &
        (df["studytime"].between(study_filter[0], study_filter[1])) &
        (df["age"].between(age_filter[0], age_filter[1])) &
        (df["address"].isin(address_filter))
    ]

    # ---- DASHBOARD METRICS ----
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Average Final Grade (G3)", round(df_filtered["G3"].mean(), 2))
    with col2:
        st.metric("Total Students", len(df_filtered))
    with col3:
        st.metric("Median Final Grade", df_filtered["G3"].median())

    # ---- TABS ----
    tab1, tab2, tab3, tab4 = st.tabs(["Dataset", "Visuals", "Correlations", "Insights"])

    # ================= TAB 1: DATASET =================
    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Raw Data")
            st.dataframe(df_filtered.head())

        with col2:
            st.subheader("Dataset Info")
            buffer = io.StringIO()
            df_filtered.info(buf=buffer)
            st.text(buffer.getvalue())

        st.subheader("Missing Values")
        st.write(df_filtered.isnull().sum())

        st.subheader("Summary Statistics")
        st.write(df_filtered.describe())


    # ================= TAB 2: VISUALIZATIONS =================
    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Boxplot of Final Grade (G3)")
            fig, ax = plt.subplots()
            sns.boxplot(x=df_filtered["G3"], ax=ax)
            st.pyplot(fig)

        with col2:
            st.subheader("Gender vs Final Grade (G3)")
            fig = px.box(df_filtered, x="sex", y="G3", title="G3 Score by Gender")
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})

        st.subheader("📈 Interactive Scatter: Study Time vs Final Grade (G3)")
        fig2 = px.scatter(df_filtered, x="studytime", y="G3",
                          color="sex",
                          size="G3",
                          hover_data=["G1", "G2"],
                          title="Study Time vs Final Grade")
        st.plotly_chart(fig2, use_container_width=True, config={'displayModeBar': True})

        st.subheader("Bar Chart: Parent Education vs Average Final Grade")
        avg_parent = df_filtered.groupby("Fedu")["G3"].mean().reset_index()
        fig3 = px.bar(avg_parent, x="Fedu", y="G3", title="Parent Education vs Average G3 Score")
        st.plotly_chart(fig3, use_container_width=True, config={'displayModeBar': True})

        st.subheader("Pair Plot")
        st.pyplot(sns.pairplot(df_filtered[["G1", "G2", "G3", "studytime", "failures"]]))

        st.subheader("Histogram of Final Grades (G3)")
        fig = px.histogram(df_filtered, x="G3", title="Distribution of Final Grades")
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})

        st.subheader("Age Distribution")
        fig = px.histogram(df_filtered, x="age", title="Age Distribution")
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})

        st.subheader("Gender Distribution")
        fig = px.pie(df_filtered, names="sex", title="Gender Distribution")
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})

        st.subheader("Study Time Distribution")
        fig = px.histogram(df_filtered, x="studytime", title="Study Time Distribution")
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})

        st.subheader("Failures vs Average G3")
        avg_fail = df_filtered.groupby("failures")["G3"].mean().reset_index()
        fig = px.bar(avg_fail, x="failures", y="G3", title="Number of Failures vs Average G3 Score")
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': True})

    # ================= TAB 3: CORRELATION =================
    with tab3:
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(10,5))
        numeric_df = df_filtered.select_dtypes(include=[np.number])
        sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

        st.subheader("Top Correlations with G3")
        st.write(numeric_df.corr()["G3"].sort_values(ascending=False))

    # ================= TAB 4: INSIGHTS (ANSWERS) =================
    with tab4:
        numeric_df = df_filtered.select_dtypes(include=[np.number])
        corr = numeric_df.corr()

        st.write("### 🔍 Key Findings")

        st.write("**1. Highest correlation with G1:**")
        st.write(numeric_df.corr()["G1"].sort_values(ascending=False).head(4))

        st.write("**Highest correlation with G2:**")
        st.write(numeric_df.corr()["G2"].sort_values(ascending=False).head(4))

        st.write("**Highest correlation with G3:**")
        st.write(numeric_df.corr()["G3"].sort_values(ascending=False).head(4))

        st.write("**2. Study time correlation with G1:**")
        st.write(corr["studytime"]["G1"])

        st.write("**Study time correlation with G2:**")
        st.write(corr["studytime"]["G2"])

        st.write("**Study time correlation with G3:**")
        st.write(corr["studytime"]["G3"])

        st.write("**3. Insights from boxplot:**")
        st.write("""
        - Shows distribution of final grades and identifies outliers.
        - If the median is closer to the top, most students score high.
        - Points outside whiskers indicate students with very low or very high performance.
        """)

        st.write("**4. Gender impact on G1 score:**")
        gender_avg_g1 = df_filtered.groupby("sex")["G1"].mean()
        st.write(gender_avg_g1)

        st.write("**Gender impact on G2 score:**")
        gender_avg_g2 = df_filtered.groupby("sex")["G2"].mean()
        st.write(gender_avg_g2)

        st.write("**Gender impact on G3 score:**")
        gender_avg_g3 = df_filtered.groupby("sex")["G3"].mean()
        st.write(gender_avg_g3)
        st.write("📌 This shows whether male or female students perform better on average.")

else:
    st.warning("Please upload the student-mat.csv file")
