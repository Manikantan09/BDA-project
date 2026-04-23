# Dataset Specification: Global Earthquake Catalog (USGS)

## 1. Dataset Overview
This dataset is constructed dynamically using the **United States Geological Survey (USGS) Earthquake Hazards Program API**. It represents a real-world, open-source collection of global seismic events, strictly filtered and formatted for **Automated Machine Learning (AutoML)** and **Explainable AI (SHAP)** analysis.

*   **Source**: USGS FDSN Web Service (Public Domain / U.S. Government)
*   **Format**: Structured Tabular Data (CSV)
*   **Records**: ~13,000+ (depending on time query, typically 1 year of M2.5+ events)
*   **Domain**: Seismology / Geophysics

## 2. Feature Description (Input Variables)
All features are numerical, ensuring full compatibility with logistic regression, random forests, and gradient boosting models without complex preprocessing.

| Feature Name | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| **Latitude** | Float | Degrees | Geographic coordinate specifying the north-south position of the epicenter. |
| **Longitude** | Float | Degrees | Geographic coordinate specifying the east-west position of the epicenter. |
| **Depth_km** | Float | Kilometers | The depth where the earthquake rupture began (hypocenter). Deeper quakes often cause less surface damage. |
| **Magnitude** | Float | Richter/Moment | The measure of seismic energy released. (Used to derive the target, but also useful as a regressor). |
| **Gap_degrees** | Float | Degrees | The largest azimuthal gap between azimuthally adjacent stations (0-360). Smaller values indicate better sensor coverage and higher reliability. |
| **RMS_Sec** | Float | Seconds | Root Mean Square residual of travel time. A measure of the fit error of the location algorithm; lower is better. |
| **timestamp_numeric** | Float | Unix Timestamp | The UTC time of the event converted to a continuous numeric scalar (seconds since 1970). |

## 3. Target Variable
For the purpose of **Risk Classification**, the target `Is_Significant_Disaster` is derived from the `Magnitude` column.

*   **Column Name**: `Is_Significant_Disaster`
*   **Type**: Binary Classification (Integer)
*   **Values**:
    *   `0`: **Minor/Light Event** (Magnitude <= 4.5). Generally felt but rarely causes damage.
    *   `1`: **Significant Disaster** (Magnitude > 4.5). Potential for damage to infrastructure and risk to human safety.

## 4. Suitability for Machine Learning

### AutoML Compatibility
*   **No Unstructured Data**: The dataset contains purely numerical floats and integers.
*   **Imputable**: Missing values in `Gap_degrees` or `RMS_Sec` are handled via KNN Imputation within the pipeline.
*   **Scaled**: Features like `timestamp_numeric` (large scale) and `Depth_km` (small scale) are normalized using StandardScaler.

### Explainability (SHAP)
This dataset is ideal for feature importance analysis:
*   **Physical Interpretation**:
    *   *Depth vs. Impact*: SHAP plots can reveal if shallower earthquakes (low `Depth_km`) contribute more to the "Significant Disaster" prediction.
    *   *Geospatial Clusters*: SHAP interaction plots between `Latitude` and `Longitude` can highlight high-risk fault lines (e.g., Ring of Fire).

## 5. Academic & Ethical Statement
*   **Open Source**: The data is provided by the USGS under the public domain, making it plagiarism-safe and free for academic use.
*   **Ethical Use**: The dataset is used for *disaster preparedness and risk reduction*, aligning with "AI for Social Good" principles. No Personally Identifiable Information (PII) is involved.
