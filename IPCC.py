import pandas as pd
import numpy as np 
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

#--------------------------------------------Preprocessing--------------------------------------------
# Load the dataset
data = pd.read_csv('weather_forecast_data.csv')  

print(data.isnull().sum())  # Check for missing values

# Drop Missing Values
dropped_data = data.dropna()
# Replace with Average for numeric columns only
numeric_data = data.select_dtypes(include=['number'])

data[numeric_data.columns] = numeric_data.fillna(numeric_data.mean()) # Fill missing values in numeric cols with mean
print(data.isnull().sum())


# Separate features and labels
features = data.iloc[:, :-1]
labels = data.iloc[:, -1]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Splitting data
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# -------------------------------------------- Naïve Bayes Model --------------------------------------------
# Initialize the Naïve Bayes model
model = GaussianNB()

# Train the model
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Accuracy, Precision, Recall, and Classification
naiveBayes_accuracy = accuracy_score(y_test, y_pred)
naiveBayes_precision = precision_score(y_test, y_pred, average='weighted')
naiveBayes_recall = recall_score(y_test, y_pred, average='weighted')

print(f"\nNaïve Bayes Accuracy: {naiveBayes_accuracy:.2f}")
print(f"Naïve Bayes Precision: {naiveBayes_precision:.2f}")
print(f"Naïve Bayes Recall: {naiveBayes_recall:.2f}")
print("\nNaïve Bayes Classification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------------------- kNN Model --------------------------------------------

# Initialize the kNN model
k = 5  
model = KNeighborsClassifier(n_neighbors = k)

# Train the model
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Accuracy, Precision, Recall, and Classification
KNN_accuracy = accuracy_score(y_test, y_pred)
KNN_precision = precision_score(y_test, y_pred, average='weighted')
KNN_recall = recall_score(y_test, y_pred, average='weighted')

print(f"\nkNN Accuracy: {KNN_accuracy:.2f}")
print(f"KNN Precision: {KNN_precision:.2f}")
print(f"KNN Recall: {KNN_recall:.2f}")
print("\nKNN Classification Report:")
print(classification_report(y_test, y_pred))
# -------------------------------------------- Decision Tree Model --------------------------------------------

# Initialize the Decision Tree model
model = DecisionTreeClassifier(criterion='entropy', max_depth = 5, random_state = 42) 

# Train the model
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Accuracy, Precision, Recall, and Classification
decisionTree_accuracy = accuracy_score(y_test, y_pred)
decisionTree_precision = precision_score(y_test, y_pred, average='weighted')
decisionTree_recall = recall_score(y_test, y_pred, average='weighted')

print(f"\nDecision Tree Accuracy: {decisionTree_accuracy:.2f}")
print(f"Decision Tree Precision: {decisionTree_precision:.2f}")
print(f"Decision Tree Recall: {decisionTree_recall:.2f}")
print("\nDecision Tree Classification Report:")
print(classification_report(y_test, y_pred))


# -------------------------------------------- KNN Implemented Model --------------------------------------------

def eucDis(p1, p2):
    return np.sqrt(np.sum((p1 - p2) ** 2))

def predict(X_train, y_train, X_test, k):
    for test_point in X_test:
        neighbours = []
        for train_point in X_train:
            distance = eucDis(test_point, train_point)
            neighbours.append(distance)
    return 




