# Weather Data Analysis and Prediction System

A comprehensive Python system for analyzing historical weather data and predicting future temperature trends using machine learning techniques.

## 🌤️ Features

- **Historical Weather Data Generation**: Create realistic synthetic weather datasets
- **Comprehensive Data Analysis**: Statistical analysis, seasonal patterns, and extreme weather event detection
- **Advanced Visualization**: Interactive dashboards and static plots
- **Machine Learning Prediction**: Linear Regression and Random Forest models
- **Time Series Forecasting**: Future temperature predictions with confidence metrics
- **Modular Design**: Easy-to-use command-line interface

## 📋 Requirements

- Python 3.7+
- See `requirements.txt` for package dependencies

## 🚀 Quick Start

### Installation

1. Clone or download the project files
2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Run Complete Analysis Pipeline

The easiest way to get started is to run the complete pipeline:

```bash
python main.py pipeline --plots --interactive --save-models
```

This will:
1. Generate 4 years of synthetic weather data (2020-2023)
2. Perform comprehensive analysis
3. Train machine learning models
4. Generate visualizations and interactive dashboard
5. Predict future temperatures
6. Save all results

## 📖 Detailed Usage

### Command Line Interface

The system provides several commands for different tasks:

#### 1. Generate Weather Data
```bash
python main.py generate --start-date 2020-01-01 --end-date 2023-12-31 --location "New York"
```

Options:
- `--start-date`: Start date (YYYY-MM-DD format)
- `--end-date`: End date (YYYY-MM-DD format)  
- `--location`: Location name for the dataset
- `--output`: Custom output filename

#### 2. Analyze Weather Data
```bash
python main.py analyze --data weather_data.csv --plots --interactive
```

Options:
- `--data`: Input CSV file (default: weather_data.csv)
- `--plots`: Generate visualization plots
- `--interactive`: Create interactive HTML dashboard

#### 3. Train Prediction Models
```bash
python main.py train --data weather_data.csv --plots --save-models
```

Options:
- `--data`: Input CSV file
- `--plots`: Generate prediction accuracy plots
- `--save-models`: Save trained models to disk

#### 4. Predict Future Weather
```bash
python main.py predict --data weather_data.csv --days 30 --model random_forest --output predictions.csv
```

Options:
- `--data`: Input CSV file
- `--days`: Number of days to predict (default: 30)
- `--model`: Model to use (linear or random_forest)
- `--output`: Save predictions to CSV file

## 📊 Output Files

The system generates several output files:

### Data Files
- `weather_data.csv`: Historical weather dataset
- `predictions.csv`: Future temperature predictions (if specified)

### Visualization Files
- `weather_analysis.png`: Comprehensive analysis plots
- `linear_predictions.png`: Linear regression predictions
- `random_forest_predictions.png`: Random Forest predictions
- `random_forest_feature_importance.png`: Feature importance chart
- `weather_dashboard.html`: Interactive dashboard (if enabled)

### Model Files
- `linear_model.pkl`: Trained Linear Regression model
- `linear_scaler.pkl`: Feature scaler for Linear Regression
- `random_forest_model.pkl`: Trained Random Forest model

## 🧠 Machine Learning Models

### Linear Regression
- Uses standardized features
- Good for understanding linear relationships
- Fast training and prediction

### Random Forest Regressor
- Captures non-linear patterns
- Feature importance analysis
- Generally better accuracy for weather data

### Features Used
- **Temporal features**: Month, day of year, week of year
- **Cyclical encoding**: Sin/cos transformations for seasonal patterns
- **Lag features**: Previous days' temperatures (1, 2, 3, 7, 14 days)
- **Rolling statistics**: Moving averages and standard deviations (7, 14, 30 days)
- **Weather interactions**: Temperature with humidity and wind speed

## 📈 Analysis Capabilities

### Statistical Analysis
- Basic statistics (mean, min, max, std deviation)
- Monthly and seasonal patterns
- Correlation analysis between weather variables

### Extreme Weather Detection
- Hot days (>30°C)
- Cold days (<0°C)
- Heavy precipitation days (>20mm)
- High wind days (>25 km/h)

### Visualization Types
- Time series plots
- Monthly averages
- Temperature distributions
- Correlation heatmaps
- Interactive dashboards

## 🔧 Advanced Usage

### Custom Data Analysis

You can use the modules directly in Python:

```python
from weather_analyzer import WeatherAnalyzer
from temperature_predictor import TemperaturePredictor

# Load and analyze data
analyzer = WeatherAnalyzer('your_data.csv')
analyzer.basic_statistics()
analyzer.plot_temperature_trends()

# Train custom models
predictor = TemperaturePredictor('your_data.csv')
X_train, X_val, X_test, y_train, y_val, y_test = predictor.split_data()
predictor.train_random_forest(X_train, y_train)
```

### Model Persistence

Models are automatically saved and can be reloaded:

```python
# Load pre-trained models
predictor = TemperaturePredictor('weather_data.csv')
predictor.load_models()

# Make predictions
predictions = predictor.predict_future('random_forest', days_ahead=60)
```

## 📝 Project Structure

```
weather-analysis-prediction/
├── main.py                 # Main application and CLI
├── data_generator.py       # Synthetic weather data generation
├── weather_analyzer.py     # Data analysis and visualization
├── temperature_predictor.py # ML models and prediction
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── Generated outputs/      # Various output files
```

## 🎯 Example Results

After running the complete pipeline, you'll get:

- **Dataset**: 4 years (1461 days) of realistic weather data
- **Analysis**: Comprehensive statistics and seasonal patterns
- **Models**: Two trained ML models with ~85-95% accuracy
- **Predictions**: 30-day future temperature forecast
- **Visualizations**: Multiple plots and interactive dashboard

Typical model performance:
- **Linear Regression**: RMSE ~2-3°C, R² ~0.85
- **Random Forest**: RMSE ~1-2°C, R² ~0.95

## 🔬 Technical Details

### Data Generation Algorithm
The synthetic data generator creates realistic weather patterns using:
- Seasonal temperature curves (sinusoidal patterns)
- Daily variations and random noise
- Correlated weather variables (humidity, wind, precipitation)
- Extreme weather events simulation

### Model Training Pipeline
1. **Feature Engineering**: Time-based, lag, and rolling features
2. **Data Splitting**: 70% train, 10% validation, 20% test (chronological)
3. **Model Training**: Hyperparameter-tuned algorithms
4. **Evaluation**: RMSE, MAE, and R² metrics
5. **Visualization**: Prediction accuracy and feature importance

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**: Make sure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Memory Issues**: Reduce dataset size or use fewer features
3. **Plot Display**: Use `plt.show()` or save plots to files
4. **Model Loading**: Ensure model files exist before trying to load

### Performance Tips

- Use Random Forest for better accuracy
- Enable feature importance analysis
- Generate longer datasets for better model training
- Use interactive dashboard for detailed exploration

## 🤝 Contributing

Feel free to contribute by:
- Adding new weather variables
- Implementing different ML algorithms
- Improving visualization capabilities
- Adding real weather data integration

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

Built with:
- pandas for data manipulation
- scikit-learn for machine learning
- matplotlib and seaborn for visualization
- plotly for interactive dashboards

---

**Happy Weather Analysis! 🌤️**
