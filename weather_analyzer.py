import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

class WeatherAnalyzer:
    def __init__(self, data_file='weather_data.csv'):
        """
        Initialize the WeatherAnalyzer with data from CSV file
        """
        self.data = pd.read_csv(data_file)
        self.data['date'] = pd.to_datetime(self.data['date'])
        self.data['year'] = self.data['date'].dt.year
        self.data['month'] = self.data['date'].dt.month
        self.data['day_of_year'] = self.data['date'].dt.dayofyear
        
    def basic_statistics(self):
        """
        Display basic statistics of the weather data
        """
        print("=== Weather Data Statistics ===")
        print(f"Data period: {self.data['date'].min().date()} to {self.data['date'].max().date()}")
        print(f"Total days: {len(self.data)}")
        print(f"Location: {self.data['location'].iloc[0]}")
        print("\nTemperature Statistics:")
        print(f"  Mean: {self.data['temperature_celsius'].mean():.1f}°C")
        print(f"  Max: {self.data['temperature_celsius'].max():.1f}°C")
        print(f"  Min: {self.data['temperature_celsius'].min():.1f}°C")
        print(f"  Std Dev: {self.data['temperature_celsius'].std():.1f}°C")
        
        print("\nHumidity Statistics:")
        print(f"  Mean: {self.data['humidity_percent'].mean():.1f}%")
        print(f"  Max: {self.data['humidity_percent'].max():.1f}%")
        print(f"  Min: {self.data['humidity_percent'].min():.1f}%")
        
        print("\nWind Speed Statistics:")
        print(f"  Mean: {self.data['wind_speed_kmh'].mean():.1f} km/h")
        print(f"  Max: {self.data['wind_speed_kmh'].max():.1f} km/h")
        
        print("\nPrecipitation Statistics:")
        print(f"  Total: {self.data['precipitation_mm'].sum():.1f} mm")
        print(f"  Rainy days: {(self.data['precipitation_mm'] > 0).sum()}")
        
    def plot_temperature_trends(self, save_plots=True):
        """
        Create comprehensive temperature trend visualizations
        """
        # Set style
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Weather Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Temperature over time
        axes[0, 0].plot(self.data['date'], self.data['temperature_celsius'], 
                       color='red', alpha=0.7, linewidth=0.8)
        axes[0, 0].set_title('Temperature Over Time')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Temperature (°C)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Monthly average temperatures
        monthly_avg = self.data.groupby('month')['temperature_celsius'].mean()
        axes[0, 1].bar(monthly_avg.index, monthly_avg.values, color='orange', alpha=0.7)
        axes[0, 1].set_title('Average Monthly Temperature')
        axes[0, 1].set_xlabel('Month')
        axes[0, 1].set_ylabel('Temperature (°C)')
        axes[0, 1].set_xticks(range(1, 13))
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Temperature distribution
        axes[1, 0].hist(self.data['temperature_celsius'], bins=30, color='skyblue', 
                       alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Temperature Distribution')
        axes[1, 0].set_xlabel('Temperature (°C)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Correlation heatmap
        correlation_data = self.data[['temperature_celsius', 'humidity_percent', 
                                   'wind_speed_kmh', 'precipitation_mm']].corr()
        sns.heatmap(correlation_data, annot=True, cmap='coolwarm', center=0, 
                   ax=axes[1, 1], fmt='.2f')
        axes[1, 1].set_title('Weather Variables Correlation')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('weather_analysis.png', dpi=300, bbox_inches='tight')
            print("Analysis plots saved as 'weather_analysis.png'")
        
        plt.show()
        
    def create_interactive_dashboard(self):
        """
        Create an interactive dashboard using Plotly
        """
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Temperature Trend', 'Humidity', 'Wind Speed', 
                          'Precipitation', 'Monthly Averages', 'Temperature Distribution'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Temperature trend
        fig.add_trace(
            go.Scatter(x=self.data['date'], y=self.data['temperature_celsius'],
                      mode='lines', name='Temperature', line=dict(color='red')),
            row=1, col=1
        )
        
        # Humidity
        fig.add_trace(
            go.Scatter(x=self.data['date'], y=self.data['humidity_percent'],
                      mode='lines', name='Humidity', line=dict(color='blue')),
            row=1, col=2
        )
        
        # Wind Speed
        fig.add_trace(
            go.Scatter(x=self.data['date'], y=self.data['wind_speed_kmh'],
                      mode='lines', name='Wind Speed', line=dict(color='green')),
            row=2, col=1
        )
        
        # Precipitation
        fig.add_trace(
            go.Bar(x=self.data['date'], y=self.data['precipitation_mm'],
                  name='Precipitation', marker_color='cyan'),
            row=2, col=2
        )
        
        # Monthly averages
        monthly_avg = self.data.groupby('month')['temperature_celsius'].mean().reset_index()
        fig.add_trace(
            go.Bar(x=monthly_avg['month'], y=monthly_avg['temperature_celsius'],
                  name='Monthly Avg Temp', marker_color='orange'),
            row=3, col=1
        )
        
        # Temperature distribution
        fig.add_trace(
            go.Histogram(x=self.data['temperature_celsius'], nbinsx=30,
                        name='Temp Distribution', marker_color='lightblue'),
            row=3, col=2
        )
        
        fig.update_layout(
            height=1200,
            title_text="Interactive Weather Dashboard",
            showlegend=False
        )
        
        fig.write_html('weather_dashboard.html')
        print("Interactive dashboard saved as 'weather_dashboard.html'")
        
        return fig
    
    def seasonal_analysis(self):
        """
        Perform seasonal analysis
        """
        seasons = {
            'Spring': [3, 4, 5],
            'Summer': [6, 7, 8],
            'Fall': [9, 10, 11],
            'Winter': [12, 1, 2]
        }
        
        print("\n=== Seasonal Analysis ===")
        for season_name, months in seasons.items():
            season_data = self.data[self.data['month'].isin(months)]
            avg_temp = season_data['temperature_celsius'].mean()
            avg_humidity = season_data['humidity_percent'].mean()
            total_precip = season_data['precipitation_mm'].sum()
            
            print(f"\n{season_name}:")
            print(f"  Average Temperature: {avg_temp:.1f}°C")
            print(f"  Average Humidity: {avg_humidity:.1f}%")
            print(f"  Total Precipitation: {total_precip:.1f} mm")
            print(f"  Number of Days: {len(season_data)}")
    
    def extreme_weather_events(self):
        """
        Identify extreme weather events
        """
        print("\n=== Extreme Weather Events ===")
        
        # Hot days (> 30°C)
        hot_days = self.data[self.data['temperature_celsius'] > 30]
        print(f"\nHot Days (>30°C): {len(hot_days)} days")
        if len(hot_days) > 0:
            print(f"  Hottest: {hot_days['temperature_celsius'].max():.1f}°C on {hot_days.loc[hot_days['temperature_celsius'].idxmax(), 'date'].date()}")
        
        # Cold days (< 0°C)
        cold_days = self.data[self.data['temperature_celsius'] < 0]
        print(f"\nCold Days (<0°C): {len(cold_days)} days")
        if len(cold_days) > 0:
            print(f"  Coldest: {cold_days['temperature_celsius'].min():.1f}°C on {cold_days.loc[cold_days['temperature_celsius'].idxmin(), 'date'].date()}")
        
        # High precipitation days (> 20mm)
        rainy_days = self.data[self.data['precipitation_mm'] > 20]
        print(f"\nHeavy Rain Days (>20mm): {len(rainy_days)} days")
        if len(rainy_days) > 0:
            print(f"  Wettest: {rainy_days['precipitation_mm'].max():.1f}mm on {rainy_days.loc[rainy_days['precipitation_mm'].idxmax(), 'date'].date()}")
        
        # High wind days (> 25 km/h)
        windy_days = self.data[self.data['wind_speed_kmh'] > 25]
        print(f"\nWindy Days (>25 km/h): {len(windy_days)} days")
        if len(windy_days) > 0:
            print(f"  Windiest: {windy_days['wind_speed_kmh'].max():.1f} km/h on {windy_days.loc[windy_days['wind_speed_kmh'].idxmax(), 'date'].date()}")

if __name__ == "__main__":
    # Example usage
    analyzer = WeatherAnalyzer()
    analyzer.basic_statistics()
    analyzer.seasonal_analysis()
    analyzer.extreme_weather_events()
    analyzer.plot_temperature_trends()
    analyzer.create_interactive_dashboard()
