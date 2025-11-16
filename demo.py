#!/usr/bin/env python3
"""
Simple demonstration of the Weather Analysis and Prediction System
"""

import warnings
warnings.filterwarnings('ignore')

from data_generator import generate_weather_data
from weather_analyzer import WeatherAnalyzer
from temperature_predictor import TemperaturePredictor

def main():
    print("🌤️  Weather Data Analysis and Prediction System Demo")
    print("=" * 60)
    
    # Step 1: Generate sample data
    print("\n📍 STEP 1: Generating Weather Data...")
    weather_data = generate_weather_data('2022-01-01', '2023-12-31', 'Demo City')
    weather_data.to_csv('demo_weather_data.csv', index=False)
    print(f"✅ Generated {len(weather_data)} days of weather data")
    
    # Step 2: Analyze the data
    print("\n📍 STEP 2: Analyzing Weather Data...")
    analyzer = WeatherAnalyzer('demo_weather_data.csv')
    analyzer.basic_statistics()
    
    # Step 3: Train prediction models
    print("\n📍 STEP 3: Training Prediction Models...")
    predictor = TemperaturePredictor('demo_weather_data.csv')
    X_train, X_val, X_test, y_train, y_val, y_test = predictor.split_data()
    
    print("Training Linear Regression model...")
    predictor.train_linear_regression(X_train, y_train)
    
    print("Training Random Forest model...")
    predictor.train_random_forest(X_train, y_train)
    
    # Step 4: Evaluate models
    print("\n📍 STEP 4: Evaluating Models...")
    linear_results = predictor.evaluate_model('linear', X_test, y_test)
    rf_results = predictor.evaluate_model('random_forest', X_test, y_test)
    
    # Step 5: Make predictions
    print("\n📍 STEP 5: Making Future Predictions...")
    predictions = predictor.predict_future('random_forest', days_ahead=7)
    
    if predictions is not None:
        print("\n📅 7-Day Weather Forecast:")
        for _, row in predictions.iterrows():
            print(f"  {row['date'].strftime('%Y-%m-%d')}: {row['predicted_temperature']:.1f}°C")
    
    print(f"\n🌡️  Forecast Summary:")
    print(f"  Average: {predictions['predicted_temperature'].mean():.1f}°C")
    print(f"  Range: {predictions['predicted_temperature'].min():.1f}°C to {predictions['predicted_temperature'].max():.1f}°C")
    
    print("\n🎉 Demo completed successfully!")
    print("\n📁 Files generated:")
    print("  - demo_weather_data.csv (sample data)")
    print("  - Various analysis plots (if you run the full analyzer)")

if __name__ == "__main__":
    main()
