import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


#--------------------------------------------Preprocessing--------------------------------------------
# Load the dataset
data = pd.read_csv('weather_forecast_data.csv')  

print(data.isnull().sum())  # Check for missing values

# Drop Missing Values
dropped_data = data.dropna()


# Replace with Average for numeric columns only
numeric_data = data.select_dtypes(include=['number']) # Select only numeric columns

data[numeric_data.columns] = numeric_data.fillna(numeric_data.mean()) # Fill missing values in numeric cols with mean
print(data.isnull().sum())


# Separate features and labels
features = data.iloc[:, :-1]
labels = data.iloc[:, -1]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Splitting data
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)