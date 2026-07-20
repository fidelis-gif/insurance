import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import pickle

# ----------------------------
# Load Model
# ----------------------------
model = pickle.load(open("model.pkl", "rb"))

# ----------------------------
# Load Dataset (Cached)
# ----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("insurance.csv")

df = load_data()

# ----------------------------
# Convert Data for Download
# ----------------------------
@st.cache_data
def convert_df(df):
    return df.to_csv(index=False).encode("utf-8")


# ----------------------------
# App Title
# ----------------------------
st.header("Insurance Prediction using Machine Learning", divider="rainbow")

# ----------------------------
# Sidebar
# ----------------------------
st.sidebar.title("Navigation")

options = st.sidebar.radio(
    "Select an option:",
    ["Exploratory Data Analysis", "Insurance Prediction"]
)


# ----------------------------
# Exploratory Data Analysis
# ----------------------------
def stats():

    st.header("📊 Exploratory Data Analysis")

    st.dataframe(df)

    csv = convert_df(df)

    st.download_button(
        label="Download Dataset",
        data=csv,
        file_name="insurance.csv",
        mime="text/csv",
    )

    fig1 = px.histogram(df, x="sex", color="smoker", barmode="group")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.histogram(df, x="children", color="smoker", barmode="group")
    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.histogram(df, x="region", color="smoker", barmode="group")
    st.plotly_chart(fig3, use_container_width=True)

    fig4 = px.box(df, x="smoker", y="charges", color="sex")
    st.plotly_chart(fig4, use_container_width=True)

    fig5 = ff.create_distplot([df["age"]], ["Age"])
    st.plotly_chart(fig5, use_container_width=True)

    fig6 = ff.create_distplot([df["bmi"]], ["BMI"])
    st.plotly_chart(fig6, use_container_width=True)

    fig7 = px.scatter(
        df,
        x="age",
        y="charges",
        color="smoker",
        opacity=0.7,
        trendline="ols",
    )
    st.plotly_chart(fig7, use_container_width=True)

    fig8 = px.scatter(df, x="bmi", y="charges", color="smoker")
    st.plotly_chart(fig8, use_container_width=True)


# ----------------------------
# Prediction
# ----------------------------
def predict(age, sex, bmi, children, smoker, region):

    # Encode categorical variables
    sex = 1 if sex == "Male" else 0
    smoker = 1 if smoker == "Yes" else 0

    region_dict = {
        "northeast": 0,
        "southwest": 1,
        "southeast": 2,
        "northwest": 3,
    }

    region = region_dict[region]

    input_data = np.array(
        [[age, sex, bmi, children, smoker, region]],
        dtype=np.float64,
    )

    prediction = model.predict(input_data)

    return prediction[0]


# ----------------------------
# Prediction Page
# ----------------------------
def enterdata():

    st.header("Insurance Charge Prediction")

    age = st.number_input(
        "Enter your age",
        min_value=18,
        max_value=100,
        value=25,
    )

    sex = st.selectbox(
        "Select Gender",
        ["Male", "Female"],
    )

    bmi = st.number_input(
        "Enter BMI",
        min_value=10.0,
        max_value=60.0,
        value=25.0,
    )

    children = st.selectbox(
        "Number of Children",
        [0, 1, 2, 3, 4, 5],
    )

    smoker = st.selectbox(
        "Smoker",
        ["Yes", "No"],
    )

    region = st.selectbox(
        "Region",
        ["northeast", "northwest", "southeast", "southwest"],
    )

    if st.button("Predict"):

        prediction = predict(
            age,
            sex,
            bmi,
            children,
            smoker,
            region,
        )

        st.success(f"Estimated Insurance Charge: ${prediction:,.2f}")


# ----------------------------
# Navigation
# ----------------------------
if options == "Exploratory Data Analysis":
    stats()

elif options == "Insurance Prediction":
    enterdata()
