import streamlit as st
import pandas as pd
import pickle

# -------------------------------
# 1️⃣ Load Pickled Objects
# -------------------------------
with open("financial_data_analysis.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("encoder_y.pkl", "rb") as f:
    encoder_y = pickle.load(f)

with open("columns.pkl", "rb") as f:
    model_columns = pickle.load(f)

# -------------------------------
# 2️⃣ Streamlit Title
# -------------------------------
st.title("💰 Financial Inclusion Prediction App (Kenya Dataset)")
st.write(
    """
    This app predicts whether a person **has a bank account**
    based on their demographic and socioeconomic details.
    """
)

# -------------------------------
# 3️⃣ Input Form
# -------------------------------
with st.form("financial_form"):

    st.subheader("👤 Respondent Information")

    country = st.selectbox("Country", ["Kenya", "Rwanda", "Tanzania", "Uganda"])
    location_type = st.selectbox("Location Type", ["Urban", "Rural"])
    cellphone_access = st.selectbox("Cellphone Access", ["Yes", "No"])
    household_size = st.number_input("Household Size", min_value=1, max_value=50, value=3)
    age_of_respondent = st.number_input("Age of Respondent", min_value=15, max_value=100, value=30)
    gender_of_respondent = st.selectbox("Gender", ["Male", "Female"])
    relationship_with_head = st.selectbox(
        "Relationship with Head of Household",
        ["Head of Household", "Spouse", "Child", "Parent", "Other relative", "Other non-relatives"]
    )
    marital_status = st.selectbox(
        "Marital Status",
        ["Married/Living together", "Single/Never Married", "Divorced/Separated", "Widowed"]
    )
    education_level = st.selectbox(
        "Education Level",
        [
            "No formal education", "Primary education", "Secondary education",
            "Vocational/Specialised training", "Tertiary education"
        ]
    )
    job_type = st.selectbox(
        "Job Type",
        [
            "Self employed", "Government Dependent", "Formally employed Private",
            "Formally employed Government", "Informally employed",
            "Farming and Fishing", "Remittance Dependent", "Other Income", "Unemployed"
        ]
    )

    # 🔧 Threshold control
    threshold = st.slider(
        "Adjust Decision Threshold",
        0.0, 1.0, 0.35, 0.01,
        help="Lower this if the model predicts 'No' too often."
    )

    submitted = st.form_submit_button("🔍 Predict Bank Account Ownership")

# -------------------------------
# 4️⃣ Prediction Logic
# -------------------------------
if submitted:
    try:
        # Input dictionary (consistent with dataset)
        input_dict = {
            "country": [country],
            "location_type": [location_type],
            "cellphone_access": [cellphone_access],
            "household_size": [household_size],
            "age_of_respondent": [age_of_respondent],
            "gender_of_respondent": [gender_of_respondent],
            "relationship_with_head": [relationship_with_head],
            "marital_status": [marital_status],
            "education_level": [education_level],
            "job_type": [job_type],
        }

        input_df = pd.DataFrame(input_dict)

        # One-hot encode categorical columns
        input_encoded = pd.get_dummies(input_df, drop_first=True)

        # Scale numeric columns
        numerical_cols = ["household_size", "age_of_respondent"]
        input_encoded[numerical_cols] = scaler.transform(input_encoded[numerical_cols])

        # Align columns
        input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

        # Predict probability
        proba = model.predict_proba(input_encoded)[0][1]

        # Apply custom threshold
        result = "has a bank account" if proba > threshold else "has no bank account"

        # -------------------------------
        # 5️⃣ Display Results
        # -------------------------------
        st.markdown(f"### 🔹 Predicted Probability: **{proba:.2f}**")
        st.markdown(f"### ⚙️ Threshold: **{threshold}**")

        if result == "has a bank account":
            st.success(f"✅ The respondent **{result}**.")
        else:
            st.warning(f"❌ The respondent **{result}**.")

        with st.expander("📊 View Encoded Features"):
            st.write(input_encoded)

    except Exception as e:
        st.error(f"⚠️ Error during prediction: {e}")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Developed by Regina Mulei | GoMyCode Data Science Project")



