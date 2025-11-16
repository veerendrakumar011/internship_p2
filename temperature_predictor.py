import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import pickle
from datetime import datetime, timedelta

class TemperaturePredictor:
    def __init__(self, data_file='weather_data.csv'):
        """
        Initialize the TemperaturePredictor with weather data
        """
        self.data = pd.read_csv(data_file)
        self.data['date'] = pd.to_datetime(self.data['date'])
        self.prepare_features()
        self.models = {}
        self.scalers = {}
        
    def prepare_features(self):
        """
        Prepare features for machine learning models
        """
        # Time-based features
        self.data['year'] = self.data['date'].dt.year
        self.data['month'] = self.data['date'].dt.month
        self.data['day'] = self.data['date'].dt.day
        self.data['day_of_year'] = self.data['date'].dt.dayofyear
        self.data['week_of_year'] = self.data['date'].dt.isocalendar().week
        
        # Cyclical encoding for seasonal patterns
        self.data['month_sin'] = np.sin(2 * np.pi * self.data['month'] / 12)
        self.data['month_cos'] = np.cos(2 * np.pi * self.data['month'] / 12)
        self.data['day_sin'] = np.sin(2 * np.pi * self.data['day_of_year'] / 365)
        self.data['day_cos'] = np.cos(2 * np.pi * self.data['day_of_year'] / 365)
        
        # Lag features (previous days' temperatures)
        for lag in [1, 2, 3, 7, 14]:
            self.data[f'temp_lag_{lag}'] = self.data['temperature_celsius'].shift(lag)
        
        # Rolling statistics
        for window in [7, 14, 30]:
            self.data[f'temp_rolling_mean_{window}'] = self.data['temperature_celsius'].rolling(window).mean()
            self.data[f'temp_rolling_std_{window}'] = self.data['temperature_celsius'].rolling(window).std()
        
        # Weather interaction features
        self.data['temp_humidity_interaction'] = self.data['temperature_celsius'] * self.data['humidity_percent']
        self.data['temp_wind_interaction'] = self.data['temperature_celsius'] * self.data['wind_speed_kmh']
        
        # Remove rows with NaN values (from lag and rolling features)
        self.data = self.data.dropna()
        
    def split_data(self, test_size=0.2, validation_size=0.1):
        """
        Split data into training, validation, and test sets
        """
        # Define feature columns
        feature_cols = [
            'month', 'day_of_year', 'week_of_year',
            'month_sin', 'month_cos', 'day_sin', 'day_cos',
            'humidity_percent', 'wind_speed_kmh', 'precipitation_mm',
            'temp_lag_1', 'temp_lag_2', 'temp_lag_3', 'temp_lag_7', 'temp_lag_14',
            'temp_rolling_mean_7', 'temp_rolling_std_7',
            'temp_rolling_mean_14', 'temp_rolling_std_14',
            'temp_rolling_mean_30', 'temp_rolling_std_30',
            'temp_humidity_interaction', 'temp_wind_interaction'
        ]
        
        self.feature_cols = feature_cols
        X = self.data[feature_cols]
        y = self.data['temperature_celsius']
        
        # Split into train+val and test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, shuffle=False
        )
        
        # Split train+val into train and validation
        val_size_adjusted = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42, shuffle=False
        )
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_linear_regression(self, X_train, y_train):
        """
        Train Linear Regression model
        """
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        # Train model
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        
        self.models['linear'] = model
        self.scalers['linear'] = scaler
        
        print("Linear Regression model trained successfully")
        return model
    
    def train_random_forest(self, X_train, y_train):
        """
        Train Random Forest Regressor model
        """
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        self.models['random_forest'] = model
        self.scalers['random_forest'] = None
        
        print("Random Forest model trained successfully")
        return model
    
    def evaluate_model(self, model_name, X_test, y_test):
        """
        Evaluate model performance
        """
        model = self.models[model_name]
        scaler = self.scalers[model_name]
        
        # Scale test data if needed
        if scaler is not None:
            X_test_scaled = scaler.transform(X_test)
            y_pred = model.predict(X_test_scaled)
        else:
            y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n=== {model_name.upper()} Model Evaluation ===")
        print(f"RMSE: {rmse:.2f}°C")
        print(f"MAE: {mae:.2f}°C")
        print(f"R² Score: {r2:.3f}")
        
        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred
        }
    
    def plot_predictions(self, y_test, y_pred, model_name, save_plots=True):
        """
        Plot actual vs predicted temperatures
        """
        plt.figure(figsize=(15, 5))
        
        # Plot first 100 predictions for clarity
        n_points = min(100, len(y_test))
        
        plt.subplot(1, 2, 1)
        plt.plot(y_test.values[:n_points], label='Actual', color='blue', alpha=0.7)
        plt.plot(y_pred[:n_points], label='Predicted', color='red', alpha=0.7)
        plt.title(f'{model_name} - Actual vs Predicted (First {n_points} points)')
        plt.xlabel('Time')
        plt.ylabel('Temperature (°C)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Scatter plot
        plt.subplot(1, 2, 2)
        plt.scatter(y_test, y_pred, alpha=0.5, s=10)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Temperature (°C)')
        plt.ylabel('Predicted Temperature (°C)')
        plt.title(f'{model_name} - Prediction Accuracy')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig(f'{model_name}_predictions.png', dpi=300, bbox_inches='tight')
            print(f"Prediction plots saved as '{model_name}_predictions.png'")
        
        plt.show()
    
    def feature_importance(self, model_name='random_forest'):
        """
        Display feature importance for tree-based models
        """
        if model_name not in self.models:
            print(f"Model {model_name} not trained yet")
            return
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': self.feature_cols,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print(f"\n=== Feature Importance ({model_name}) ===")
            print(feature_importance_df.head(10))
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            top_features = feature_importance_df.head(15)
            plt.barh(top_features['feature'], top_features['importance'])
            plt.title(f'Feature Importance - {model_name}')
            plt.xlabel('Importance')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(f'{model_name}_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def predict_future(self, model_name='random_forest', days_ahead=30):
        """
        Predict future temperatures
        """
        if model_name not in self.models:
            print(f"Model {model_name} not trained yet")
            return None
        
        model = self.models[model_name]
        scaler = self.scalers[model_name]
        
        # Get the last date from data
        last_date = self.data['date'].max()
        predictions = []
        
        # Create features for future predictions
        for i in range(1, days_ahead + 1):
            future_date = last_date + timedelta(days=i)
            
            # Create feature dictionary
            features = {
                'month': future_date.month,
                'day_of_year': future_date.timetuple().tm_yday,
                'week_of_year': future_date.isocalendar().week,
                'month_sin': np.sin(2 * np.pi * future_date.month / 12),
                'month_cos': np.cos(2 * np.pi * future_date.month / 12),
                'day_sin': np.sin(2 * np.pi * future_date.timetuple().tm_yday / 365),
                'day_cos': np.cos(2 * np.pi * future_date.timetuple().tm_yday / 365),
            }
            
            # Use average values for weather features (in real scenario, these would be forecasts)
            features.update({
                'humidity_percent': self.data['humidity_percent'].mean(),
                'wind_speed_kmh': self.data['wind_speed_kmh'].mean(),
                'precipitation_mm': 0,  # Assume no precipitation for simplicity
            })
            
            # For lag features, use recent historical averages
            for lag in [1, 2, 3, 7, 14]:
                features[f'temp_lag_{lag}'] = self.data['temperature_celsius'].tail(lag).mean()
            
            # Rolling statistics
            for window in [7, 14, 30]:
                features[f'temp_rolling_mean_{window}'] = self.data['temperature_celsius'].tail(window).mean()
                features[f'temp_rolling_std_{window}'] = self.data['temperature_celsius'].tail(window).std()
            
            # Interaction features
            features['temp_humidity_interaction'] = features['temp_lag_1'] * features['humidity_percent']
            features['temp_wind_interaction'] = features['temp_lag_1'] * features['wind_speed_kmh']
            
            # Create feature array
            feature_array = np.array([features[col] for col in self.feature_cols]).reshape(1, -1)
            
            # Make prediction
            if scaler is not None:
                feature_array_scaled = scaler.transform(feature_array)
                prediction = model.predict(feature_array_scaled)[0]
            else:
                prediction = model.predict(feature_array)[0]
            
            predictions.append({
                'date': future_date,
                'predicted_temperature': prediction
            })
        
        predictions_df = pd.DataFrame(predictions)
        
        print(f"\n=== {days_ahead}-Day Temperature Forecast ===")
        print(predictions_df)
        
        return predictions_df
    
    def save_models(self):
        """
        Save trained models to disk
        """
        for model_name, model in self.models.items():
            with open(f'{model_name}_model.pkl', 'wb') as f:
                pickle.dump(model, f)
            
            if self.scalers[model_name] is not None:
                with open(f'{model_name}_scaler.pkl', 'wb') as f:
                    pickle.dump(self.scalers[model_name], f)
        
        print("Models saved successfully")
    
    def load_models(self):
        """
        Load pre-trained models from disk
        """
        for model_name in ['linear', 'random_forest']:
            try:
                with open(f'{model_name}_model.pkl', 'rb') as f:
                    self.models[model_name] = pickle.load(f)
                
                try:
                    with open(f'{model_name}_scaler.pkl', 'rb') as f:
                        self.scalers[model_name] = pickle.load(f)
                except FileNotFoundError:
                    self.scalers[model_name] = None
                
                print(f"Loaded {model_name} model successfully")
            except FileNotFoundError:
                print(f"No saved {model_name} model found")

if __name__ == "__main__":
    # Example usage
    predictor = TemperaturePredictor()
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = predictor.split_data()
    
    # Train models
    predictor.train_linear_regression(X_train, y_train)
    predictor.train_random_forest(X_train, y_train)
    
    # Evaluate models
    linear_results = predictor.evaluate_model('linear', X_test, y_test)
    rf_results = predictor.evaluate_model('random_forest', X_test, y_test)
    
    # Plot predictions
    predictor.plot_predictions(y_test, linear_results['predictions'], 'linear')
    predictor.plot_predictions(y_test, rf_results['predictions'], 'random_forest')
    
    # Feature importance
    predictor.feature_importance('random_forest')
    
    # Predict future
    future_predictions = predictor.predict_future('random_forest', days_ahead=30)
    
    # Save models
    predictor.save_models()
