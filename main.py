#!/usr/bin/env python3
"""
Weather Data Analysis and Prediction System

This comprehensive system provides:
1. Historical weather data analysis
2. Temperature trend visualization
3. Machine learning-based temperature prediction
4. Interactive dashboards

Author: Weather Analysis System
"""

import sys
import os
import argparse
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import our modules
from data_generator import generate_weather_data
from weather_analyzer import WeatherAnalyzer
from temperature_predictor import TemperaturePredictor

def print_banner():
    """
    Print application banner
    """
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║          WEATHER DATA ANALYSIS AND PREDICTION SYSTEM        ║
    ║                                                              ║
    ║  Analyze historical weather data and predict future          ║
    ║  temperature trends using machine learning                   ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def generate_data(args):
    """
    Generate synthetic weather data
    """
    print("\n🌤️  Generating Weather Data...")
    print("-" * 50)
    
    weather_data = generate_weather_data(
        start_date=args.start_date,
        end_date=args.end_date,
        location=args.location
    )
    
    filename = args.output if args.output else 'weather_data.csv'
    weather_data.to_csv(filename, index=False)
    
    print(f"✅ Generated {len(weather_data)} days of weather data")
    print(f"📅 Date range: {weather_data['date'].min()} to {weather_data['date'].max()}")
    print(f"🌡️  Temperature range: {weather_data['temperature_celsius'].min():.1f}°C to {weather_data['temperature_celsius'].max():.1f}°C")
    print(f"💾 Data saved to: {filename}")
    
    return filename

def analyze_data(args):
    """
    Analyze weather data and create visualizations
    """
    print("\n📊 Analyzing Weather Data...")
    print("-" * 50)
    
    data_file = getattr(args, 'data', 'weather_data.csv')
    
    if not os.path.exists(data_file):
        print(f"❌ Data file '{data_file}' not found. Please generate data first.")
        return None
    
    analyzer = WeatherAnalyzer(data_file)
    
    # Basic statistics
    analyzer.basic_statistics()
    
    # Seasonal analysis
    analyzer.seasonal_analysis()
    
    # Extreme weather events
    analyzer.extreme_weather_events()
    
    # Generate visualizations
    if args.plots:
        print("\n📈 Generating visualizations...")
        analyzer.plot_temperature_trends(save_plots=True)
        
        if args.interactive:
            analyzer.create_interactive_dashboard()
    
    print("\n✅ Analysis complete!")
    return analyzer

def train_models(args):
    """
    Train temperature prediction models
    """
    print("\n🤖 Training Prediction Models...")
    print("-" * 50)
    
    data_file = getattr(args, 'data', 'weather_data.csv')
    
    if not os.path.exists(data_file):
        print(f"❌ Data file '{data_file}' not found. Please generate data first.")
        return None
    
    predictor = TemperaturePredictor(data_file)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = predictor.split_data()
    print(f"📊 Data split: {len(X_train)} train, {len(X_val)} validation, {len(X_test)} test samples")
    
    # Train models
    print("\n🔧 Training Linear Regression model...")
    predictor.train_linear_regression(X_train, y_train)
    
    print("\n🌲 Training Random Forest model...")
    predictor.train_random_forest(X_train, y_train)
    
    # Evaluate models
    print("\n📋 Model Evaluation:")
    linear_results = predictor.evaluate_model('linear', X_test, y_test)
    rf_results = predictor.evaluate_model('random_forest', X_test, y_test)
    
    # Generate prediction plots
    if args.plots:
        print("\n📈 Generating prediction plots...")
        predictor.plot_predictions(y_test, linear_results['predictions'], 'linear')
        predictor.plot_predictions(y_test, rf_results['predictions'], 'random_forest')
        
        # Feature importance for Random Forest
        predictor.feature_importance('random_forest')
    
    # Save models
    if args.save_models:
        predictor.save_models()
    
    print("\n✅ Model training complete!")
    return predictor

def predict_weather(args):
    """
    Make weather predictions
    """
    print("\n🔮 Predicting Future Weather...")
    print("-" * 50)
    
    data_file = getattr(args, 'data', 'weather_data.csv')
    
    if not os.path.exists(data_file):
        print(f"❌ Data file '{data_file}' not found. Please generate data first.")
        return None
    
    predictor = TemperaturePredictor(data_file)
    
    # Try to load pre-trained models, if not available, train them
    try:
        predictor.load_models()
        print("✅ Loaded pre-trained models")
    except:
        print("⚠️  No pre-trained models found. Training new models...")
        
        # Split data for training
        X_train, X_val, X_test, y_train, y_val, y_test = predictor.split_data()
        
        # Train models
        predictor.train_linear_regression(X_train, y_train)
        predictor.train_random_forest(X_train, y_train)
        
        print("✅ Models trained successfully")
    
    # Make predictions
    days_ahead = getattr(args, 'days', 30)
    model_name = getattr(args, 'model', 'random_forest')
    
    predictions = predictor.predict_future(model_name, days_ahead)
    
    if predictions is not None:
        print(f"\n📅 {days_ahead}-day forecast using {model_name} model:")
        print(f"🌡️  Average predicted temperature: {predictions['predicted_temperature'].mean():.1f}°C")
        print(f"📈 Temperature range: {predictions['predicted_temperature'].min():.1f}°C to {predictions['predicted_temperature'].max():.1f}°C")
        
        # Save predictions
        if getattr(args, 'output', None):
            predictions.to_csv(args.output, index=False)
            print(f"💾 Predictions saved to: {args.output}")
    
    return predictions

def run_full_pipeline(args):
    """
    Run the complete weather analysis pipeline
    """
    print("\n🚀 Running Complete Weather Analysis Pipeline...")
    print("-" * 60)
    
    # Step 1: Generate data
    print("\n📍 STEP 1: Data Generation")
    data_file = generate_data(args)
    
    # Step 2: Analyze data
    print("\n📍 STEP 2: Data Analysis")
    analyzer = analyze_data(args)
    
    # Step 3: Train models
    print("\n📍 STEP 3: Model Training")
    predictor = train_models(args)
    
    # Step 4: Make predictions
    print("\n📍 STEP 4: Weather Prediction")
    predictions = predict_weather(args)
    
    print("\n🎉 Complete pipeline finished successfully!")
    print("\n📁 Generated files:")
    print("   - weather_data.csv (historical data)")
    print("   - weather_analysis.png (analysis plots)")
    if getattr(args, 'interactive', False):
        print("   - weather_dashboard.html (interactive dashboard)")
    print("   - linear_predictions.png (linear regression predictions)")
    print("   - random_forest_predictions.png (random forest predictions)")
    print("   - random_forest_feature_importance.png (feature importance)")
    if getattr(args, 'save_models', False):
        print("   - linear_model.pkl (trained linear model)")
        print("   - random_forest_model.pkl (trained RF model)")
    if getattr(args, 'output', None):
        print(f"   - {args.output} (future predictions)")

def main():
    """
    Main application entry point
    """
    parser = argparse.ArgumentParser(
        description="Weather Data Analysis and Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py generate --start-date 2020-01-01 --end-date 2023-12-31
  python main.py analyze --data weather_data.csv --plots --interactive
  python main.py train --data weather_data.csv --plots --save-models
  python main.py predict --data weather_data.csv --days 30 --model random_forest
  python main.py pipeline --start-date 2020-01-01 --end-date 2023-12-31 --plots
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Generate command
    generate_parser = subparsers.add_parser('generate', help='Generate synthetic weather data')
    generate_parser.add_argument('--start-date', default='2020-01-01', help='Start date (YYYY-MM-DD)')
    generate_parser.add_argument('--end-date', default='2023-12-31', help='End date (YYYY-MM-DD)')
    generate_parser.add_argument('--location', default='Sample City', help='Location name')
    generate_parser.add_argument('--output', help='Output CSV filename')
    
    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Analyze weather data')
    analyze_parser.add_argument('--data', default='weather_data.csv', help='Input CSV file')
    analyze_parser.add_argument('--plots', action='store_true', help='Generate visualization plots')
    analyze_parser.add_argument('--interactive', action='store_true', help='Create interactive dashboard')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train prediction models')
    train_parser.add_argument('--data', default='weather_data.csv', help='Input CSV file')
    train_parser.add_argument('--plots', action='store_true', help='Generate prediction plots')
    train_parser.add_argument('--save-models', action='store_true', help='Save trained models')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Predict future weather')
    predict_parser.add_argument('--data', default='weather_data.csv', help='Input CSV file')
    predict_parser.add_argument('--days', type=int, default=30, help='Number of days to predict')
    predict_parser.add_argument('--model', choices=['linear', 'random_forest'], default='random_forest', help='Model to use')
    predict_parser.add_argument('--output', help='Output CSV file for predictions')
    
    # Pipeline command
    pipeline_parser = subparsers.add_parser('pipeline', help='Run complete analysis pipeline')
    pipeline_parser.add_argument('--start-date', default='2020-01-01', help='Start date (YYYY-MM-DD)')
    pipeline_parser.add_argument('--end-date', default='2023-12-31', help='End date (YYYY-MM-DD)')
    pipeline_parser.add_argument('--location', default='Sample City', help='Location name')
    pipeline_parser.add_argument('--plots', action='store_true', help='Generate plots')
    pipeline_parser.add_argument('--interactive', action='store_true', help='Create interactive dashboard')
    pipeline_parser.add_argument('--save-models', action='store_true', help='Save trained models')
    pipeline_parser.add_argument('--output', help='Output file for predictions')
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Execute command
    if args.command == 'generate':
        generate_data(args)
    elif args.command == 'analyze':
        analyze_data(args)
    elif args.command == 'train':
        train_models(args)
    elif args.command == 'predict':
        predict_weather(args)
    elif args.command == 'pipeline':
        run_full_pipeline(args)
    else:
        parser.print_help()
        print("\n💡 Tip: Use 'python main.py pipeline --plots' to run the complete analysis!")

if __name__ == "__main__":
    main()
