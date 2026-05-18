import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
model_path = hf_hub_download(
    repo_id="vinaykumartv/tourism-project-model",
    filename="best_tourism_project_model.joblib"
)
model = joblib.load(model_path)

# Page setup
st.set_page_config(page_title="Visit With Us", layout="wide")
st.title("🌿 Visit With Us – Wellness Tourism Predictor")
st.markdown("""
This internal tool helps staff predict whether a customer is likely to purchase
the newly introduced **Wellness Tourism Package**.
Fill in the customer details below to generate a prediction.
""")

# Three main columns
col1, col2, col3 = st.columns(3)

# --- Travel Preferences ---
with col1:
    st.subheader("✈️ Travel Preferences")

    tp1, tp2 = st.columns(2)
    with tp1:
        TypeofContact = st.selectbox("📞 Contact Type", ["Company Invited", "Self Inquiry"])
    with tp2:
        CityTier = st.selectbox("🏙️ City Tier", ["Tier 1", "Tier 2", "Tier 3"])

    tp3, tp4 = st.columns(2)
    with tp3:
        NumberOfPersonVisiting = st.number_input("👥 People Visiting", min_value=1, value=1)
    with tp4:
        NumberOfChildrenVisiting = st.number_input("👶 Children (<5 yrs)", min_value=0, value=0)

    tp5, tp6 = st.columns(2)
    with tp5:
        PreferredPropertyStar = st.number_input("⭐ Property Star", min_value=1, max_value=5, value=3)
    with tp6:
        NumberOfTrips = st.number_input("🛫 Annual Trips", min_value=1, value=1)

    tp7, tp8 = st.columns(2)
    with tp7:
        Passport = st.selectbox("🛂 Passport", ["Yes", "No"])
    with tp8:
        OwnCar = st.selectbox("🚗 Own Car", ["Yes", "No"])

    Tenure = st.number_input("🏦 Bank Tenure (years)", value=12)

# --- Customer Profile ---
with col2:
    st.subheader("👤 Customer Profile")

    cp1, cp2 = st.columns(2)
    with cp1:
        Age = st.number_input("🎂 Age", min_value=18, max_value=100, value=30)
    with cp2:
        Gender = st.selectbox("⚧ Gender", ["Male", "Female"])

    cp3, cp4 = st.columns(2)
    with cp3:
        MaritalStatus = st.selectbox("💍 Marital Status", ["Single", "Married", "Divorced"])
    with cp4:
        Occupation = st.selectbox("💼 Occupation", ["Salaried", "Freelancer"])

    cp5, cp6 = st.columns(2)
    with cp5:
        Designation = st.selectbox("🏢 Designation", ["Executive", "Managerial", "Professional", "Other"])
    with cp6:
        MonthlyIncome = st.number_input("💰 Monthly Income", min_value=0.0, value=5000.0)

# --- Sales Interaction ---
with col3:
    st.subheader("📊 Sales Interaction")

    si1, si2 = st.columns(2)
    with si1:
        PitchSatisfactionScore = st.number_input("⭐ Pitch Satisfaction", min_value=1, max_value=5, value=3)
    with si2:
        ProductPitched = st.selectbox("📦 Product Pitched", ["Basic", "Standard", "Premium"])

    si3, si4 = st.columns(2)
    with si3:
        NumberOfFollowups = st.number_input("📞 Followups", min_value=0, value=0)
    with si4:
        DurationOfPitch = st.number_input("⏱️ Pitch Duration (min)", min_value=1, value=1)
    
    # Prediction button and output directly below Customer Profile
    classification_threshold = 0.45
    if st.button("🔮 Predict Customer Interest"):
        input_data = pd.DataFrame([{
            'Age': Age,
            'TypeofContact': 1 if TypeofContact == "Company Invited" else 0,
            'CityTier': 3 if CityTier == "Tier 1" else 2 if CityTier == "Tier 2" else 1,
            'Occupation': 1 if Occupation == "Salaried" else 0,
            'Gender': Gender,
            'NumberOfPersonVisiting': NumberOfPersonVisiting,
            'PreferredPropertyStar': PreferredPropertyStar,
            'MaritalStatus': MaritalStatus,
            'NumberOfTrips': NumberOfTrips,
            'Passport': 1 if Passport == "Yes" else 0,
            'OwnCar': 1 if OwnCar == "Yes" else 0,
            'NumberOfChildrenVisiting': NumberOfChildrenVisiting,
            'Designation': Designation,
            'MonthlyIncome': MonthlyIncome,
            'PitchSatisfactionScore': PitchSatisfactionScore,
            'ProductPitched': ProductPitched,
            'NumberOfFollowups': NumberOfFollowups,
            'DurationOfPitch': DurationOfPitch,
            'Tenure': Tenure
        }])

        prediction_proba = model.predict_proba(input_data)[0, 1]
        prediction = (prediction_proba >= classification_threshold).astype(int)
        result = "✅ Likely to purchase the package" if prediction == 1 else "❌ Not likely to purchase the package"

        st.subheader("📊 Prediction Result")
        st.metric(label="Purchase Probability", value=f"{prediction_proba:.2f}")
        if prediction == 1:
            st.success(result)
        else:
            st.error(result)
