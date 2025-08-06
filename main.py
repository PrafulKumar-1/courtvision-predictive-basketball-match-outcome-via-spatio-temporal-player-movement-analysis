import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import statsmodels.api as sm

# Generate synthetic player movement data
np.random.seed(42)
n_samples = 100

# Features: Average speed, distance covered, time in key, passes made, shots taken
data = {
    'avg_speed_team1': np.random.normal(5, 1, n_samples),
    'distance_team1': np.random.normal(4000, 500, n_samples),
    'time_in_key_team1': np.random.normal(100, 20, n_samples),
    'passes_team1': np.random.randint(150, 300, n_samples),
    'shots_team1': np.random.randint(60, 90, n_samples),
    'avg_speed_team2': np.random.normal(4.8, 1.2, n_samples),
    'distance_team2': np.random.normal(3800, 600, n_samples),
    'time_in_key_team2': np.random.normal(90, 25, n_samples),
    'passes_team2': np.random.randint(140, 280, n_samples),
    'shots_team2': np.random.randint(55, 85, n_samples),
    'outcome': np.random.choice([0, 1], n_samples, p=[0.45, 0.55])  # 1 for team1 win, 0 for team2 win
}

df = pd.DataFrame(data)

# Feature Engineering: Create some interaction terms
df['speed_diff'] = df['avg_speed_team1'] - df['avg_speed_team2']
df['distance_ratio'] = df['distance_team1'] / df['distance_team2']
df['key_time_diff'] = df['time_in_key_team1'] - df['time_in_key_team2']
df['pass_diff'] = df['passes_team1'] - df['passes_team2']
df['shot_diff'] = df['shots_team1'] - df['shots_team2']

# Define features (X) and target (y)
X = df[['avg_speed_team1', 'distance_team1', 'time_in_key_team1', 'passes_team1', 'shots_team1',
        'avg_speed_team2', 'distance_team2', 'time_in_key_team2', 'passes_team2', 'shots_team2',
        'speed_diff', 'distance_ratio', 'key_time_diff', 'pass_diff', 'shot_diff']]
y = df['outcome']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train a Random Forest Classifier model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

print("Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Feature Importance
feature_importances = model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importance_df = importance_df.sort_values('Importance', ascending=False)
print("\nFeature Importances:")
print(importance_df)

# Logistic Regression for comparison and statistical significance
X_train_sm = sm.add_constant(X_train) # add constant for intercept
model_sm = sm.Logit(y_train, X_train_sm)
result_sm = model_sm.fit()
print(result_sm.summary())