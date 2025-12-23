import os
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns


st.write("App loaded -- test line!")

base = os.path.expanduser(r"C:\Users\MY BOOK\ML_PROJECT_models")

model = pickle.load(open(os.path.join(base, "tourist_model.pkl"), "rb"))
encoder_dict = pickle.load(open(os.path.join(base, "encoder.pkl"), "rb"))
feature_list = pickle.load(open(os.path.join(base, "features.pkl"),"rb"))

# ---------------------------
# Streamlit App UI
# ---------------------------
st.set_page_config(page_title="Tourist Happiness Index Predictor", page_icon="🌴", layout="centered")

st.title("🌍 Tourist Happiness Index Prediction")
st.markdown("#### Predict how happy tourists are likely to be based on trip conditions across India!")
st.markdown("---")

# Input fields
col1, col2 = st.columns(2)
with col1:
    destination = st.selectbox("Destination", ["Goa", "Kerala", "Jaipur", "Delhi", "Manali", "Varanasi", "Chennai"])
    season = st.selectbox("Season", ["Winter", "Summer", "Monsoon", "Autumn", "Spring"])
    crowd_level = st.selectbox("Crowd Level", ["Low", "Medium", "High"])
    cost_level = st.selectbox("Cost Level", ["Low", "Medium", "High"])
with col2:
    hotel_rating = st.slider("Average Hotel Rating (1-5)", 1.0, 5.0, 3.5)
    local_transport = st.slider("Local Transport Rating (1-5)", 1.0, 5.0, 3.0)
    cleanliness = st.slider("Cleanliness Score (1-10)", 1.0, 10.0, 7.0)
    safety = st.slider("Safety Rating (1-10)", 1.0, 10.0, 8.0)

input_data = {
    "Destination": destination,
    "Season": season,
    "Crowd_Level": crowd_level,
    "Cost_Level": cost_level,
    "Hotel_Rating": hotel_rating,
    "Local_Transport_Rating": local_transport,
    "Cleanliness": cleanliness,
    "Safety": safety
}
input_df = pd.DataFrame([input_data])


for col, enc in encoder_dict.items():
    if col in input_df.columns:
        input_df[col] = enc.transform(input_df[col])


for col in feature_list:
    if col not in input_df.columns:
        input_df[col] = 0
input_df = input_df[feature_list]

if st.button("🎯 Predict Happiness Index"):
    prediction = model.predict(input_df)[0]
    st.markdown("---")
    st.markdown(f"<h3 style='text-align:center; color:#00b300;'>Predicted Tourist Happiness Index: <b>{prediction:.2f}</b> 🌞</h3>", unsafe_allow_html=True)


    st.markdown("### 📊 Visual Insights")

    try:
        feature_importance = pd.DataFrame({
            "Feature": feature_list,
            "Importance": np.abs(model.feature_importances_)
        }).sort_values("Importance", ascending=False).head(10)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(x="Importance", y="Feature", data=feature_importance, ax=ax)
        plt.title("Top 10 Important Features Influencing Tourist Happiness")
        st.pyplot(fig)
    except Exception as e:
        st.info("Feature importances are unavailable or model does not support it.")

    st.markdown("---")
    if prediction > 8:
        st.success("💚 Excellent Tourist Experience! High Happiness Expected.")
    elif prediction > 5:
        st.warning("💛 Moderate Happiness. Some improvements possible.")
    else:
        st.error("❤ Low Happiness Level! Major issues for tourists.")

st.markdown("<hr>", unsafe_allow_html=True)
st.caption("Developed by Athul MU | Powered by Streamlit+ML")
