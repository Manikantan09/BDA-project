import pandas as pd
import requests
import io

def fetch_usgs_earthquake_data(start_date="2024-01-01", end_date="2024-06-30", min_magnitude=4.0):
    """
    Fetches real-world earthquake data from the USGS API.
    
    Parameters:
    - start_date (str): YYYY-MM-DD
    - end_date (str): YYYY-MM-DD
    - min_magnitude (float): Minimum magnitude to retrieve
    
    Returns:
    - pd.DataFrame: Cleaned DataFrame suitable for ML
    """
    url = "https://earthquake.usgs.gov/fdsnws/event/1/query"
    params = {
        "format": "csv",
        "starttime": start_date,
        "endtime": end_date,
        "minmagnitude": min_magnitude,
        "orderby": "time"
    }
    
    print(f"Fetching data from USGS: {url} with params {params}")
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        
        # Read CSV from response content
        df = pd.read_csv(io.StringIO(response.text))
        
        # Select relevant columns
        # time, latitude, longitude, depth, mag, magType, nst, gap, dmin, rms, net, id, updated, place, type, horizontalError, depthError, magError, magNst, status, locationSource, magSource
        
        # We want features for prediction. For a simple demo:
        # Features: latitude, longitude, depth, gap, rms
        # Target: mag (Regression) or is_significant (Binary Classification > 4.5)
        
        # Let's clean it up
        df['time'] = pd.to_datetime(df['time'])
        
        # Extract timestamp as a feature (e.g., specific time of year might not matters geologically in short term, but let's keep it numeric)
        df['timestamp_numeric'] = df['time'].astype('int64') // 10**9
        
        # Create a binary target for classification: Is it a "Significant" Earthquake? (e.g. mag > 4.5)
        # Or let user choose. We'll provide 'mag' as a column.
        
        # Rename for clarity
        df = df.rename(columns={
            'latitude': 'Latitude',
            'longitude': 'Longitude',
            'depth': 'Depth_km',
            'mag': 'Magnitude',
            'gap': 'Gap_degrees',
            'rms': 'RMS_Sec'
        })
        
        # Fill missing values if any (gap and rms often have missing vals)
        # We will handle imputation in the pipeline, but let's do a quick fill for 'gap' with max (worst case) or median
        # Actually, let's leave it to our pipeline's Imputer.
        
        # Filter mostly useful columns
        columns_to_keep = ['Latitude', 'Longitude', 'Depth_km', 'Magnitude', 'Gap_degrees', 'RMS_Sec', 'timestamp_numeric']
        # available columns might vary, so we intersect
        available_cols = [c for c in columns_to_keep if c in df.columns]
        df = df[available_cols]
        
        # Drop rows where target 'Magnitude' is missing (should be none from API filter, but safecheck)
        df = df.dropna(subset=['Magnitude'])
        
        # Add a binary target for classification convenience
        df['Is_Significant_Disaster'] = (df['Magnitude'] > 4.5).astype(int)
        
        return df
        
    except Exception as e:
        print(f"Error fetching USGS data: {e}")
        raise e
