# Natural Disaster Prediction System (AutoML)

A machine learning-based system to predict natural disasters (Earthquakes, Floods) using AutoML, Synthetic Data Generation, and Real-World USGS Data Integration. Built with **Streamlit** (UI) and **Scikit-Learn** / **Optuna** (Backend).

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

## � Abstract

Natural disasters, such as earthquakes and floods, pose significant threats to human safety and infrastructure. This project presents a machine learning-based **Natural Disaster Prediction System** designed to forecast the probability and severity of such events using real-time environmental data. Leveraging an **Automated Machine Learning (AutoML)** pipeline, the system dynamically selects and optimizes classification models to predict disaster occurrences with high accuracy.

It features seamless integration with the **USGS Earthquake Catalog** for live data retrieval, a **synthetic data generator** for comprehensive simulation, and an interactive **Streamlit dashboard** for real-time risk assessment. By incorporating **Explainable AI (SHAP)**, the system provides transparent insights into critical factors like seismic magnitude and rainfall intensity, empowering stakeholders with actionable data for early warning and strategic resource allocation.

## �🚀 Key Features

*   **AutoML Pipeline**: Automatically trains, tunes, and evaluates Random Forest models (optimized for speed).
*   **Real-World Data Integration**: Direct API integration with **USGS Earthquake Catalog** to fetch live global earthquake data.
*   **Synthetic Data Generator**: Create realistic synthetic datasets for generic disaster scenarios (Rainfall, Seismic Intensity, River Level, etc.).
*   **Interactive Dashboard**: User-friendly web interface powered by Streamlit.
*   **Explainable AI (XAI)**: SHAP (SHapley Additive exPlanations) plots to visualize feature importance.
*   **Sample Data**: Built-in support for loading standard datasets (e.g., Titanic, Disaster demos).

## 🛠️ Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/yourusername/Natural-Disaster-Prediction.git
    cd Natural-Disaster-Prediction
    ```

2.  **Install Dependencies**:
    ```bash
    ```

## 🌍 Real-World Applications

This system is designed to be a prototype for **Real-Time Disaster Management**:

1.  **Early Warning System (EWS)**:
    *   By connecting to live IoT sensors (Rain gauges, Seismometers), the model can predict flood or earthquake probability in real-time (e.g., every 10 seconds).
    *   *Example*: If `Rainfall > 50mm` and `River_Level > 8m`, the system predicts **Flood (Class 1)** and triggers an alert.

2.  **Resource Allocation**:
    *   Governments can use the `Disaster_Probability` map to pre-position rescue teams in high-risk zones *before* the disaster strikes.

3.  **Urban Planning & Insurance**:
    *   Long-term analysis of `Seismic_Intensity` and `Soil_Moisture` helps identifies "Red Zones" where construction should be restricted or insurance premiums adjusted.

## 🖥️ Usage

1.  **Run the Streamlit Dashboard**:
    ```bash
    python -m streamlit run app.py
    ```

2.  **Navigate directly in your browser**:
    *   Open [http://localhost:8501](http://localhost:8501)

3.  **Workflow**:
    *   **Step 1: Get Data**
        *   *Option A*: Upload your own CSV.
        *   *Option B*: Click **"Generate Synthetic Disaster Data"** in the sidebar.
        *   *Option C*: Click **"Load Real-World Earthquake Data (USGS)"** in the sidebar.
    *   **Step 2: Select Target**
        *   Choose the column you want to predict (e.g., `Disaster_Occurred`, `Is_Significant_Disaster`).
    *   **Step 3: Run AI**
        *   Click **"Run AutoML Pipeline"**.
    *   **Step 4: Analyze**
        *   View Accuracy, F1 Score, and SHAP Explainability plots.

## 📂 Project Structure

```
Natural-Disaster-Prediction/
├── app.py                  # Main Streamlit Application
├── requirements.txt        # Python Dependencies
├── src/
│   ├── data_processing.py  # Data cleaning, preprocessing, SMOTE
│   ├── model_training.py   # AutoML logic (Random Forest, Optuna)
│   ├── evaluation.py       # Metrics calculation
│   ├── explainability.py   # SHAP plots
│   ├── data_generator.py   # Synthetic data generation logic
│   └── real_data_fetcher.py# USGS API integration
└── verify_pipeline.py      # Script to verify system health
```

## 📊 Dataset Details

### 1. Synthetic Disaster Data
Generates ~2000 records with probabilistic logic for:
*   **Flood Risk**: High Rainfall + High River Level + Saturated Soil.
*   **Earthquake Risk**: High Seismic Intensity.
*   **Features**: `Rainfall_mm`, `Seismic_Intensity`, `Temperature_C`, `Humidity`, `River_Level_m`, `Soil_Moisture`.

### 2. USGS Earthquake Data (Real-World)
Fetches recent data (e.g., 2024 to present) from the [USGS API](https://earthquake.usgs.gov/).
*   **Features**: `Latitude`, `Longitude`, `Depth_km`, `Magnitude`, `Gap`, `RMS`.
*   **Target**: `Is_Significant_Disaster` (Binary: Magnitude > 4.5).

## 🧪 Verification

To verify that the backend pipeline is working correctly without the UI:

```bash
python verify_pipeline.py
```

## 🤝 Contributing

Contributions are welcome! Please open an issue or submit a pull request for any improvements.

## 📜 License

This project is open-source and available under the MIT License.
