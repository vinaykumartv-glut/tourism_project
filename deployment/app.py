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

# App title and description
st.set_page_config(page_title="Visit With Us", layout="wide")
st.title("🌿 Visit With Us – Wellness Tourism Predictor")
st.markdown("""
This internal tool helps staff predict whether a customer is likely to purchase 
the newly introduced **Wellness Tourism Package**.  
Fill in the customer details below to generate a prediction.
""")

# Sidebar info
st.sidebar.header("ℹ️ About")
st.sidebar.write("""
- Predicts customer interest in the Wellness Tourism Package  
- Uses a trained ML model hosted on HuggingFace  
- Threshold set at 0.45 for classification
""")

# Input sections
st.header("👤 Customer Profile")
with st.expander("Demographics"):
    Age = st.number_input("Age", min_value=18, max_value=100, value=30)
    Gender = st.selectbox("Gender", ["Male", "Female"])
    MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    Occupation = st.selectbox("Occupation", ["Salaried", "Freelancer"])
    Designation = st.selectbox("Designation", ["Executive", "Managerial", "Professional", "Other"])
    MonthlyIncome = st.number_input("Monthly Income", min_value=0.0, value=5000.0)

with st.expander("Travel Preferences"):
    TypeofContact = st.selectbox("Type of Contact", ["Company Invited", "Self Inquiry"])
    CityTier = st.selectbox("City Tier", ["Tier 1", "Tier 2", "Tier 3"])
    NumberOfPersonVisiting = st.number_input("Number of People Visiting", min_value=1, value=1)
    NumberOfChildrenVisiting = st.number_input("Children Visiting (<5 years)", min_value=0, value=0)
    PreferredPropertyStar = st.number_input("Preferred Property Star", min_value=1, max_value=5, value=3)
    NumberOfTrips = st.number_input("Annual Trips", min_value=1, value=1)
    Passport = st.selectbox("Passport", ["Yes", "No"])
    OwnCar = st.selectbox("Own Car", ["Yes", "No"])
    Tenure = st.number_input("Bank Tenure (years)", value=12)

with st.expander("Sales Interaction"):
    PitchSatisfactionScore = st.number_input("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)
    ProductPitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Premium"])
    NumberOfFollowups = st.number_input("Number of Followups", min_value=0, value=0)
    DurationOfPitch = st.number_input("Duration of Pitch (minutes)", min_value=1, value=1)

# Prepare input data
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

# Prediction
classification_threshold = 0.45
if st.button("🔮 Predict Customer Interest"):
    prediction_proba = model.predict_proba(input_data)[0, 1]
    prediction = (prediction_proba >= classification_threshold).astype(int)
    result = "✅ Likely to purchase the package" if prediction == 1 else "❌ Not likely to purchase the package"
    
    st.subheader("📊 Prediction Result")
    st.metric(label="Purchase Probability", value=f"{prediction_proba:.2f}")
    #st.success(result) if prediction == 1 else st.error(result)
    if prediction == 1:
      st.success(result)
    else:
      st.error(result)
