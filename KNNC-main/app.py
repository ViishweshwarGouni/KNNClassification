import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Heart Disease Prediction",
    layout="wide"
)

# Load model
model=pickle.load(
    open(
        "models/knn_model.pkl",
        "rb"
    )
)

scaler=pickle.load(
    open(
        "models/scaler.pkl",
        "rb"
    )
)

# Load data
df=pd.read_csv(
    "data/heart.csv"
)

X=df.drop(
    "target",
    axis=1
)

st.title(
    "❤️ Heart Disease Prediction using KNN"
)

st.write(
    "Enter patient details below"
)

input_data={}

for col in X.columns:

    value=st.number_input(
        col,
        value=float(
            X[col].mean()
        )
    )

    input_data[col]=value


if st.button(
    "Predict"
):

    input_df=pd.DataFrame(
        [input_data]
    )

    input_scaled=scaler.transform(
        input_df
    )

    prediction=model.predict(
        input_scaled
    )

    probability=model.predict_proba(
        input_scaled
    )

    if prediction[0]==1:

        st.error(
            "⚠️ High Risk of Heart Disease"
        )

    else:

        st.success(
            "✅ Low Risk of Heart Disease"
        )

    st.write(
        f"Confidence: {max(probability[0])*100:.2f}%"
    )