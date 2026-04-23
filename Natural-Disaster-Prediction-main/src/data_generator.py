import pandas as pd
import numpy as np

def generate_synthetic_disaster_data(n_samples=1000):
    """
    Generates a synthetic dataset for natural disaster prediction.
    Features:
    - Rainfall (mm)
    - Seismic Intensity (Richter scale equivalent)
    - Temperature (C)
    - Humidity (%)
    - River Level (m)
    - Soil Moisture (%)
    
    Target:
    - Disaster Occurred (0 or 1)
    """
    np.random.seed(42)
    
    # Generate random features
    rainfall = np.random.gamma(shape=2, scale=10, size=n_samples) # Skewed rainfall distribution
    seismic = np.random.exponential(scale=1.5, size=n_samples) # Most quakes are small
    temperature = np.random.normal(loc=25, scale=10, size=n_samples)
    humidity = np.random.uniform(low=20, high=100, size=n_samples)
    river_level = np.random.normal(loc=5, scale=2, size=n_samples)
    soil_moisture = np.random.uniform(low=10, high=90, size=n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Rainfall_mm': rainfall,
        'Seismic_Intensity': seismic,
        'Temperature_C': temperature,
        'Humidity_Percent': humidity,
        'River_Level_m': river_level,
        'Soil_Moisture_Percent': soil_moisture
    })
    
    # Define disaster logic (probabilistic)
    # Disaster probability increases with extreme values
    
    # Flood risk: High rain + High river level + High soil moisture
    flood_risk = (
        (df['Rainfall_mm'] > 30) & 
        (df['River_Level_m'] > 8) & 
        (df['Soil_Moisture_Percent'] > 70)
    ).astype(int)
    
    # Earthquake risk: High seismic intensity
    quake_risk = (df['Seismic_Intensity'] > 4.5).astype(int)
    
    # Landslide risk: High rain + High soil moisture
    landslide_risk = (
        (df['Rainfall_mm'] > 40) & 
        (df['Soil_Moisture_Percent'] > 80)
    ).astype(int)
    
    # Combine risks (logical OR)
    # Add some noise/randomness so it's not a perfect rule-based system
    base_risk = flood_risk | quake_risk | landslide_risk
    
    # Invert some labels to create noise (10% noise)
    noise = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    target = np.abs(base_risk - noise)
    
    df['Disaster_Occurred'] = target.astype(int)
    
    return df
