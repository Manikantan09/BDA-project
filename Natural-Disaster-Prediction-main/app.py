import streamlit as st
print("DEBUG: Streamlit imported")
import pandas as pd
print("DEBUG: Pandas imported")
import joblib
print("DEBUG: Joblib imported")
import os
print("DEBUG: OS imported")
print("DEBUG: Importing src modules...")
from src.data_processing import preprocess_data
print("DEBUG: preprocess_data imported")
from src.model_training import auto_train
print("DEBUG: auto_train imported")
from src.evaluation import evaluate_model
print("DEBUG: evaluate_model imported")
from src.explainability import explain_model
print("DEBUG: explain_model imported")
try:
    from src.data_generator import generate_synthetic_disaster_data
except ImportError:
    generate_synthetic_disaster_data = None
try:
    from src.real_data_fetcher import fetch_usgs_earthquake_data
except ImportError:
    fetch_usgs_earthquake_data = None
import matplotlib.pyplot as plt

st.set_page_config(page_title="AutoML Disaster Prediction", layout="wide")

st.title("AutoML for Natural Disaster Prediction")

uploaded_file = st.file_uploader("Upload your dataset (CSV)", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.session_state['df'] = df
else:
    st.sidebar.header("Sample Data")
    if st.sidebar.button("Load Demo Dataset (Titanic)"):
        # Load a well-known demo dataset for reliability
        url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
        try:
            df = pd.read_csv(url)
            st.session_state['df'] = df
            st.success("Loaded Titanic dataset!")
        except Exception as e:
            st.error(f"Failed to load dataset: {e}")

    if generate_synthetic_disaster_data is not None:
        if st.sidebar.button("Generate Synthetic Disaster Data"):
            with st.spinner("Simulating environmental data..."):
                df = generate_synthetic_disaster_data(n_samples=2000)
                st.session_state['df'] = df
                st.success("Generated synthetic disaster dataset!")

    if fetch_usgs_earthquake_data is not None:
        if st.sidebar.button("Load Real-World Earthquake Data (USGS)"):
            try:
                # Fetch recent significant data (e.g. past year, min mag 2.5) to keep it manageable but real
                with st.spinner("Fetching live earthquake data from USGS API (2024)..."):
                    # Using a static year for reproducibility/speed, but could be dynamic
                    df = fetch_usgs_earthquake_data(start_date="2024-01-01", end_date="2024-06-30", min_magnitude=4.0)
                    st.session_state['df'] = df
                    st.success(f"Fetched {len(df)} earthquake records from USGS!")
            except Exception as e:
                st.error(f"Failed to fetch USGS data: {e}")

if 'df' in st.session_state:
    df = st.session_state['df']
    st.write("Dataset Preview:")
    st.dataframe(df.head())
    
    target_options = df.columns.tolist()
    default_index = 0
    likely_targets = ['Disaster_Occurred', 'Is_Significant_Disaster', 'target', 'class', 'Survived']
    
    for t in likely_targets:
        if t in target_options:
            default_index = target_options.index(t)
            break
    
    target_column = st.selectbox("Select Target Column", target_options, index=default_index)
    
    if st.button("Run AutoML Pipeline"):
        with st.spinner("Preprocessing data..."):
            try:
                X_train, X_test, y_train, y_test, scaler, label_encoders, imputer = preprocess_data(df, target_column)
                st.success("Data preprocessing complete.")
            except Exception as e:
                st.error(f"Error in preprocessing: {e}")
                st.stop()
        
        with st.spinner("Training and optimizing models... (This may take a while)"):
            best_model = auto_train(X_train, y_train)
            
        if best_model:
            st.success("Model training complete!")
            
            st.subheader("Model Evaluation")
            metrics = evaluate_model(best_model, X_test, y_test)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            col2.metric("Precision", f"{metrics['precision']:.4f}")
            col3.metric("Recall", f"{metrics['recall']:.4f}")
            col4.metric("F1 Score", f"{metrics['f1_score']:.4f}")
            
            st.subheader("Model Explainability (SHAP)")
            with st.spinner("Generating SHAP plot..."):
                explain_model(best_model, X_test, "shap_plot.png")
                st.image("shap_plot.png")
            
            # Save model
            joblib.dump(best_model, "best_model_app.pkl")
            with open("best_model_app.pkl", "rb") as f:
                st.download_button("Download Best Model", f, file_name="best_model.pkl")
        else:
            st.error("Model training failed.")
