import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_weather_data(start_date='2020-01-01', end_date='2023-12-31', location='Sample City'):
    """
    Generate synthetic historical weather data with realistic patterns
    """
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    
    dates = []
    current_date = start
    while current_date <= end:
        dates.append(current_date)
        current_date += timedelta(days=1)
    
    # Generate realistic temperature patterns with seasonal variation
    temperatures = []
    base_temps = []
    humidities = []
    wind_speeds = []
    precipitations = []
    
    for i, date in enumerate(dates):
        # Seasonal temperature pattern (Northern Hemisphere)
        day_of_year = date.timetuple().tm_yday
        seasonal_temp = 15 + 20 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        
        # Add daily variation and random noise
        daily_variation = 5 * np.sin(2 * np.pi * i / 365) + np.random.normal(0, 2)
        temperature = seasonal_temp + daily_variation
        
        # Humidity (inversely related to temperature, with some randomness)
        humidity = 70 - (temperature - 15) * 0.5 + np.random.normal(0, 10)
        humidity = np.clip(humidity, 20, 95)
        
        # Wind speed
        wind_speed = np.random.gamma(2, 2) + np.random.normal(0, 1)
        wind_speed = np.clip(wind_speed, 0, 30)
        
        # Precipitation (more likely in winter, random events)
        precip_prob = 0.3 if day_of_year < 90 or day_of_year > 300 else 0.15
        if np.random.random() < precip_prob:
            precipitation = np.random.exponential(5)
        else:
            precipitation = 0
        
        temperatures.append(round(temperature, 1))
        base_temps.append(round(seasonal_temp, 1))
        humidities.append(round(humidity, 1))
        wind_speeds.append(round(wind_speed, 1))
        precipitations.append(round(precipitation, 2))
    
    # Create DataFrame
    data = pd.DataFrame({
        'date': dates,
        'location': location,
        'temperature_celsius': temperatures,
        'humidity_percent': humidities,
        'wind_speed_kmh': wind_speeds,
        'precipitation_mm': precipitations,
        'seasonal_base_temp': base_temps
    })
    
    return data

if __name__ == "__main__":
    # Generate sample data
    weather_data = generate_weather_data()
    
    # Save to CSV
    weather_data.to_csv('weather_data.csv', index=False)
    print(f"Generated {len(weather_data)} days of weather data")
    print(f"Date range: {weather_data['date'].min()} to {weather_data['date'].max()}")
    print(f"Temperature range: {weather_data['temperature_celsius'].min():.1f}°C to {weather_data['temperature_celsius'].max():.1f}°C")
    print("Data saved to weather_data.csv")
