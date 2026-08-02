# ==========================================================
# Customer Response Prediction using Machine Learning
# ==========================================================

import streamlit as st
import pandas as pd
import joblib

from datetime import datetime
from datetime import date

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Customer Response Prediction",
    page_icon="📊",
    layout="wide"
)

# ==========================================================
# Load Saved Artifacts
# ==========================================================

@st.cache_resource
def load_artifacts():

    model = joblib.load("models/final_xgboost_model.pkl")

    preprocessor = joblib.load("models/preprocessor.pkl")

    return model, preprocessor


model, preprocessor = load_artifacts()

# ==========================================================
# Title
# ==========================================================

st.title("📊 Customer Response Prediction")

st.markdown("""
This application predicts whether a customer is likely to respond
to a marketing campaign using a trained **XGBoost Machine Learning Model**.
""")

st.success("✅ Model Loaded Successfully")

st.divider()

# ==========================================================
# Customer Information
# ==========================================================

st.header("👤 Customer Information")

col1, col2 = st.columns(2)

with col1:

    year_birth = st.number_input(
        "Year of Birth",
        min_value=1900,
        max_value=2025,
        value=1985
    )

    income = st.number_input(
        "Annual Income",
        min_value=0.0,
        value=50000.0
    )

    education = st.selectbox(

        "Education",

        [
            "Basic",
            "2n Cycle",
            "Graduation",
            "Master",
            "PhD"
        ]
    )

    marital_status = st.selectbox(

        "Marital Status",

        [
            "Single",
            "Married",
            "Together",
            "Divorced",
            "Widow",
            "Alone",
            "YOLO",
            "Absurd"
        ]
    )

with col2:

    kidhome = st.selectbox(
        "Number of Kids",
        [0,1,2]
    )

    teenhome = st.selectbox(
        "Number of Teenagers",
        [0,1,2]
    )

    recency = st.slider(
        "Recency (Days)",
        0,
        99,
        30
    )

    customer_since = st.date_input(
        "Customer Since",
        value=date(2013,1,1)
    )

st.divider()

# ==========================================================
# Spending Information
# ==========================================================

st.header("💰 Spending Information")

col3,col4,col5 = st.columns(3)

with col3:

    mnt_wines = st.number_input(
        "Wine Spending",
        min_value=0,
        value=200
    )

    mnt_fruits = st.number_input(
        "Fruit Spending",
        min_value=0,
        value=20
    )

with col4:

    mnt_meat = st.number_input(
        "Meat Spending",
        min_value=0,
        value=100
    )

    mnt_fish = st.number_input(
        "Fish Spending",
        min_value=0,
        value=30
    )

with col5:

    mnt_sweets = st.number_input(
        "Sweet Spending",
        min_value=0,
        value=20
    )

    mnt_gold = st.number_input(
        "Gold Product Spending",
        min_value=0,
        value=40
    )

# ==========================================================
# Purchase Information
# ==========================================================

st.divider()

st.header("🛒 Purchase Information")

col6, col7 = st.columns(2)

with col6:

    num_deals = st.number_input(
        "Number of Deal Purchases",
        min_value=0,
        value=2
    )

    num_web = st.number_input(
        "Number of Web Purchases",
        min_value=0,
        value=4
    )

    num_catalog = st.number_input(
        "Number of Catalog Purchases",
        min_value=0,
        value=2
    )

with col7:

    num_store = st.number_input(
        "Number of Store Purchases",
        min_value=0,
        value=5
    )

    num_web_visits = st.number_input(
        "Number of Website Visits per Month",
        min_value=0,
        value=5
    )

# ==========================================================
# Previous Campaign History
# ==========================================================

st.divider()

st.header("📢 Previous Campaign History")

col8, col9 = st.columns(2)

with col8:

    accepted3 = st.selectbox(
        "Accepted Campaign 3",
        [0,1]
    )

    accepted4 = st.selectbox(
        "Accepted Campaign 4",
        [0,1]
    )

    accepted5 = st.selectbox(
        "Accepted Campaign 5",
        [0,1]
    )

with col9:

    accepted1 = st.selectbox(
        "Accepted Campaign 1",
        [0,1]
    )

    accepted2 = st.selectbox(
        "Accepted Campaign 2",
        [0,1]
    )

    complain = st.selectbox(
        "Customer Complaint",
        [0,1]
    )

# ==========================================================
# Feature Engineering
# ==========================================================

today = datetime.today()

age = today.year - year_birth

customer_tenure = (
    today.date() - customer_since
).days

total_spending = (

    mnt_wines +
    mnt_fruits +
    mnt_meat +
    mnt_fish +
    mnt_sweets +
    mnt_gold

)

total_purchases = (

    num_deals +
    num_web +
    num_catalog +
    num_store

)

total_children = kidhome + teenhome

is_parent = 1 if total_children > 0 else 0

total_accepted_campaigns = (

    accepted3 +
    accepted4 +
    accepted5 +
    accepted1 +
    accepted2

)

# ==========================================================
# Create Input DataFrame
# ==========================================================

input_data = pd.DataFrame({

    "Education":[education],

    "Marital_Status":[marital_status],

    "Income":[income],

    "Kidhome":[kidhome],

    "Teenhome":[teenhome],

    "Recency":[recency],

    "MntWines":[mnt_wines],

    "MntFruits":[mnt_fruits],

    "MntMeatProducts":[mnt_meat],

    "MntFishProducts":[mnt_fish],

    "MntSweetProducts":[mnt_sweets],

    "MntGoldProds":[mnt_gold],

    "NumDealsPurchases":[num_deals],

    "NumWebPurchases":[num_web],

    "NumCatalogPurchases":[num_catalog],

    "NumStorePurchases":[num_store],

    "NumWebVisitsMonth":[num_web_visits],

    "AcceptedCmp3":[accepted3],

    "AcceptedCmp4":[accepted4],

    "AcceptedCmp5":[accepted5],

    "AcceptedCmp1":[accepted1],

    "AcceptedCmp2":[accepted2],

    "Complain":[complain],

    "Age":[age],

    "Customer_Tenure":[customer_tenure],

    "Total_Spending":[total_spending],

    "Total_Purchases":[total_purchases],

    "Total_Children":[total_children],

    "Is_Parent":[is_parent],

    "Total_Accepted_Campaigns":[
        total_accepted_campaigns
    ]

})

# Display Preview

st.divider()

st.subheader("📋 Input Data Preview")

st.dataframe(input_data)  

# ==========================================================
# Prediction Button
# ==========================================================

st.divider()

st.header("🔮 Prediction")

if st.button("Predict Customer Response"):

    # ------------------------------------------
    # Preprocess the input
    # ------------------------------------------

    input_processed = preprocessor.transform(input_data)

    # ------------------------------------------
    # Prediction
    # ------------------------------------------

    prediction = model.predict(input_processed)[0]

    probability = model.predict_proba(input_processed)[0][1]

    st.divider()

    st.header("📈 Prediction Result")

    # ------------------------------------------
    # Display Prediction
    # ------------------------------------------

    if prediction == 1:

        st.success("✅ Customer is LIKELY to respond to the marketing campaign.")

    else:

        st.error("❌ Customer is NOT likely to respond to the marketing campaign.")

    # ------------------------------------------
    # Probability
    # ------------------------------------------

    st.subheader("Prediction Probability")

    st.progress(float(probability))

    st.write(f"**Probability of Response:** {probability:.2%}")

    # ------------------------------------------
    # Business Recommendation
    # ------------------------------------------

    st.subheader("💡 Recommendation")

    if probability >= 0.80:

        st.success(
            """
            High probability customer.

            ✔ Send premium offers.
            ✔ Personalized email campaigns.
            ✔ High-value promotions.
            """
        )

    elif probability >= 0.60:

        st.info(
            """
            Moderate probability customer.

            ✔ Send promotional coupons.
            ✔ Product recommendations.
            ✔ Loyalty rewards.
            """
        )

    elif probability >= 0.40:

        st.warning(
            """
            Low-to-moderate probability.

            ✔ Reminder emails.
            ✔ Small discounts.
            ✔ Seasonal campaigns.
            """
        )

    else:

        st.error(
            """
            Very low probability.

            ✔ Avoid expensive campaigns.
            ✔ Include only in mass marketing.
            """
        )

    # ------------------------------------------
    # Customer Summary
    # ------------------------------------------

    st.divider()

    st.subheader("📋 Customer Summary")

    summary = pd.DataFrame({

        "Feature":[
            "Age",
            "Income",
            "Total Spending",
            "Total Purchases",
            "Total Children",
            "Customer Tenure",
            "Accepted Campaigns"
        ],

        "Value":[
            age,
            income,
            total_spending,
            total_purchases,
            total_children,
            customer_tenure,
            total_accepted_campaigns
        ]

    })

    st.table(summary)

# ==========================================================
# Sidebar
# ==========================================================

st.sidebar.title("📊 Customer Response Prediction")

st.sidebar.markdown("---")

st.sidebar.header("📖 About Project")

st.sidebar.write("""
This application predicts whether a customer is likely to respond to a marketing campaign using a Machine Learning model.

The model was trained using customer demographic information, spending behaviour, purchase history and previous campaign responses.
""")

st.sidebar.markdown("---")

st.sidebar.header("🤖 Machine Learning Model")

st.sidebar.write("""
**Model Used**

✅ XGBoost Classifier

**Target Variable**

Customer Response

**Prediction**

0 → Not Likely to Respond

1 → Likely to Respond
""")

st.sidebar.markdown("---")

st.sidebar.header("📊 Dataset")

st.sidebar.write("""
Marketing Campaign Dataset

Number of Customers : **2240**

Classification Problem

Target Classes

• Response = 0

• Response = 1
""")

st.sidebar.markdown("---")

st.sidebar.header("🛠 Technologies Used")

st.sidebar.write("""
- Python

- Pandas

- NumPy

- Scikit-Learn

- XGBoost

- Streamlit
""")

st.sidebar.markdown("---")

st.sidebar.header("📈 Model Performance")

st.sidebar.metric(
    "ROC-AUC",
    "0.907"
)

st.sidebar.metric(
    "Accuracy",
    "89.5%"
)

st.sidebar.metric(
    "Precision",
    "76.3%"
)

st.sidebar.metric(
    "Recall",
    "43.3%"
)

st.sidebar.metric(
    "F1 Score",
    "55.2%"
)

st.sidebar.markdown("---")

st.sidebar.success("✅ Deployment Completed")  


# ==========================================================
# Footer
# ==========================================================

st.divider()

st.markdown("## 📌 About This Application")

st.info("""
This application demonstrates an end-to-end Machine Learning workflow including:

• Data Cleaning

• Exploratory Data Analysis (EDA)

• Feature Engineering

• Data Preprocessing

• Model Training

• Hyperparameter Tuning

• Model Evaluation

• Model Explainability

• Model Deployment using Streamlit
""")

st.markdown("---")

st.markdown(
"""
<div style='text-align:center;'>

### Customer Response Prediction using Machine Learning

Developed using Python, Scikit-Learn, XGBoost and Streamlit.

Created as an end-to-end Machine Learning Portfolio Project.

</div>
""",
unsafe_allow_html=True
)