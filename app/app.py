import streamlit as st
import joblib
import pandas as pd

# Page settings
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Load model
model = joblib.load('app/house_price_model.pkl')

# Title
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>
    🏠 Smart House Price Prediction AI
    </h1>

    <h4 style='text-align: center;'>
    Predict house prices instantly using Machine Learning
    </h4>

    <hr>
    """,
    unsafe_allow_html=True
)

# Sidebar
st.sidebar.header("🏡 Enter House Features")

area = st.sidebar.number_input(
    "Area (sq ft)",
    min_value=0
)

bedrooms = st.sidebar.number_input(
    "Bedrooms",
    min_value=1,
    step=1
)

bathrooms = st.sidebar.number_input(
    "Bathrooms",
    min_value=1,
    step=1
)

stories = st.sidebar.number_input(
    "Stories",
    min_value=1,
    step=1
)

parking = st.sidebar.number_input(
    "Parking Spaces",
    min_value=0,
    step=1
)

mainroad = st.sidebar.selectbox(
    "Main Road Access",
    ["yes", "no"]
)

guestroom = st.sidebar.selectbox(
    "Guest Room",
    ["yes", "no"]
)

basement = st.sidebar.selectbox(
    "Basement",
    ["yes", "no"]
)

hotwaterheating = st.sidebar.selectbox(
    "Hot Water Heating",
    ["yes", "no"]
)

airconditioning = st.sidebar.selectbox(
    "Air Conditioning",
    ["yes", "no"]
)

prefarea = st.sidebar.selectbox(
    "Preferred Area",
    ["yes", "no"]
)

furnishingstatus = st.sidebar.selectbox(
    "Furnishing Status",
    ["furnished", "semi-furnished", "unfurnished"]
)

# House image
st.image(
    "https://images.unsplash.com/photo-1568605114967-8130f3a36994",
    use_container_width=True
)

st.write("")

# Show selected values
st.subheader("📋 Selected House Details")

col1, col2, col3 = st.columns(3)

with col1:
    st.info(f"📏 Area: {area} sq ft")
    st.info(f"🛏 Bedrooms: {bedrooms}")

with col2:
    st.info(f"🛁 Bathrooms: {bathrooms}")
    st.info(f"🏢 Stories: {stories}")

with col3:
    st.info(f"🚗 Parking: {parking}")
    st.info(f"❄ AC: {airconditioning}")

# Create dataframe
input_data = pd.DataFrame({
    'area':[area],
    'bedrooms':[bedrooms],
    'bathrooms':[bathrooms],
    'stories':[stories],
    'mainroad':[mainroad],
    'guestroom':[guestroom],
    'hotwaterheating':[hotwaterheating],
    'basement':[basement],
    'airconditioning':[airconditioning],
    'parking':[parking],
    'prefarea':[prefarea],
    'furnishingstatus':[furnishingstatus]
})

# Convert categorical columns
input_data = pd.get_dummies(input_data)

# Training columns
training_columns = [
    'area',
    'bedrooms',
    'bathrooms',
    'stories',
    'parking',
    'mainroad_no',
    'mainroad_yes',
    'guestroom_no',
    'guestroom_yes',
    'hotwaterheating_no',
    'hotwaterheating_yes',
    'basement_no',
    'basement_yes',
    'furnishingstatus_furnished',
    'furnishingstatus_semi-furnished',
    'furnishingstatus_unfurnished',
    'airconditioning_no',
    'airconditioning_yes',
    'prefarea_no',
    'prefarea_yes'
]

# Add missing columns
for col in training_columns:
    if col not in input_data.columns:
        input_data[col] = 0

# Correct column order
input_data = input_data[training_columns]

# Prediction button
st.write("")
st.write("")

if st.button("🔮 Predict House Price"):

    prediction = model.predict(input_data)

    st.success(
        f"🏠 Estimated House Price: ₹ {prediction[0]:,.2f}"
    )

    st.balloons()

# Footer
st.markdown(
    """
    <hr>
    <center>
    Made with ❤️ using Streamlit & Machine Learning
    </center>
    """,
    unsafe_allow_html=True
)
