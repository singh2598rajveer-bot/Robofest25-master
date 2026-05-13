import streamlit as st
import pandas as pd
import joblib
import os
import folium
from streamlit_folium import st_folium

# --- 1. Dashboard Configuration ---
# Must be the first Streamlit command. Sets the page to wide mode and sets title.
st.set_page_config(
    page_title="Tactical Infiltration Risk Mapper",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Force a dark tactical theme using Streamlit markdown styling
st.markdown("""
    <style>
    .big-font {
        font-size:30px !important;
        font-weight: bold;
    }
    .high-risk {
        color: #ff4b4b;
    }
    .low-risk {
        color: #00cc96;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🛰️ Offline AI Infiltration Risk Mapping System")
st.markdown("---")

# --- 2. Load AI Assets ---
# @st.cache_resource ensures the model only loads once, keeping the app fast
@st.cache_resource
def load_models():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        model = joblib.load(os.path.join(script_dir, 'model.pkl'))
        encoder = joblib.load(os.path.join(script_dir, 'encoder.pkl'))
        return model, encoder
    except FileNotFoundError:
        st.error("⚠️ Critical Error: 'model.pkl' or 'encoder.pkl' not found. Ensure they are in the same directory.")
        return None, None

model, encoder = load_models()

if model is None or encoder is None:
    st.stop() # Halts the app if models are missing

# --- 3. Sidebar: Operational Inputs ---
st.sidebar.header("📍 Operational Parameters")
st.sidebar.markdown("Enter sector conditions for predictive analysis:")

# Defaulting to the coordinates we used earlier
lat_input = st.sidebar.number_input("Latitude", value=34.502100, format="%.6f")
lon_input = st.sidebar.number_input("Longitude", value=74.205500, format="%.6f")

terrain_input = st.sidebar.selectbox("Terrain Type", ['Mountain', 'Forest', 'River', 'Valley'])
weather_input = st.sidebar.selectbox("Weather Conditions", ['Clear', 'Fog', 'Rain', 'Snow'])
season_input = st.sidebar.selectbox("Season", ['Summer', 'Winter', 'Monsoon', 'Spring'])

# ... [Keep Sections 1, 2, and 3 exactly the same] ...

# --- NEW: Initialize Session State ---
# This creates a "memory bank" for our app
if 'prediction_generated' not in st.session_state:
    st.session_state.prediction_generated = False

# --- 4. Prediction Logic ---
# When the button is clicked, we save it to our memory bank
if st.sidebar.button("Generate Prediction", type="primary"):
    st.session_state.prediction_generated = True

# Now, instead of checking if the button is currently being clicked,
# we check our memory bank to see if it was EVER clicked.
if st.session_state.prediction_generated:
    
    # Bundle inputs for the model
    input_data = pd.DataFrame({
        'Latitude': [lat_input],
        'Longitude': [lon_input],
        'Terrain_Type': [terrain_input],
        'Weather': [weather_input],
        'Season': [season_input]
    })
    
    # Preprocess categorical data
    cat_cols = ['Terrain_Type', 'Weather', 'Season']
    encoded_data = encoder.transform(input_data[cat_cols])
    encoded_cols = encoder.get_feature_names_out(cat_cols)
    encoded_df = pd.DataFrame(encoded_data, columns=encoded_cols)
    
    # Merge for final prediction array
    X_processed = pd.concat([input_data[['Latitude', 'Longitude']], encoded_df], axis=1)
    
    # Predict
    prediction = model.predict(X_processed)[0]
    
    # --- 5. UI Rendering: Text & Map ---
    
    # Render Assessment Text
    if prediction == 1:
        st.markdown('<p class="big-font high-risk">⚠️ THREAT LEVEL: HIGH RISK OF INFILTRATION DETECTED</p>', unsafe_allow_html=True)
        st.warning("Recommendation: Deploy forward surveillance assets, optimize patrol routes, and alert QRTs in this sector.")
        marker_color = 'red'
        icon_type = 'warning'
    else:
        st.markdown('<p class="big-font low-risk">✅ THREAT LEVEL: LOW RISK SECTOR</p>', unsafe_allow_html=True)
        st.success("Recommendation: Maintain standard perimeter protocols.")
        marker_color = 'green'
        icon_type = 'ok-sign'
        
    st.markdown("---")
    st.subheader("Tactical Deployment Map")

    # Generate Folium Map
    tactical_map = folium.Map(location=[lat_input, lon_input], zoom_start=13, tiles="CartoDB dark_matter")
    
    # Add the marker based on risk level
    folium.Marker(
        location=[lat_input, lon_input],
        popup=f"Risk: {'High' if prediction == 1 else 'Low'}<br>Terrain: {terrain_input}<br>Weather: {weather_input}",
        icon=folium.Icon(color=marker_color, icon=icon_type)
    ).add_to(tactical_map)

    # Render map in Streamlit (Added returned_objects=[] to stop the map from constantly refreshing)
    st_folium(tactical_map, width=1200, height=500, returned_objects=[])
    
else:
    # Default screen before button is clicked
    st.info("👈 Input operational parameters in the sidebar and click 'Generate Prediction' to map sector risk.")