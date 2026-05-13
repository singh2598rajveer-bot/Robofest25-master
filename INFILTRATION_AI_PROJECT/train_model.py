import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# 1. Load the Data
# Using os to ensure we are looking in the exact same directory as the script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'historical_data.csv')

print("Loading data...")
df = pd.read_csv(csv_path)

# Separate features (X) and the target variable (y)
X = df[['Latitude', 'Longitude', 'Terrain_Type', 'Weather', 'Season']]
y = df['Risk_Level']

# 2. Preprocess the Categorical Data
print("Preprocessing categorical features...")
categorical_columns = ['Terrain_Type', 'Weather', 'Season']

# We use OneHotEncoding to turn text categories into binary columns (0s and 1s)
# handle_unknown='ignore' ensures that if the model later sees a new category in production, it won't crash
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

# Fit the encoder to our categorical data and transform it
encoded_data = encoder.fit_transform(X[categorical_columns])

# Get the new column names (e.g., 'Weather_Fog', 'Terrain_Type_Mountain')
encoded_columns = encoder.get_feature_names_out(categorical_columns)
encoded_df = pd.DataFrame(encoded_data, columns=encoded_columns)

# Drop the original text columns and merge the new encoded columns with Latitude/Longitude
X_numerical = X[['Latitude', 'Longitude']].reset_index(drop=True)
X_processed = pd.concat([X_numerical, encoded_df], axis=1)

# Split the data into 80% training data and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

# 3. Train the Random Forest Classifier
print("Training the Random Forest model...")
# n_estimators=100 means the "forest" will consist of 100 decision trees
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate the Model's Accuracy
print("Evaluating model performance...")
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n--- Model Results ---")
print(f"Overall Accuracy: {accuracy * 100:.2f}%\n")
print("Detailed Classification Report:")
print(classification_report(y_test, y_pred))
print("---------------------\n")

# 5. Save the Model and Encoder for Offline Use
print("Saving model and encoder...")
model_path = os.path.join(script_dir, 'model.pkl')
encoder_path = os.path.join(script_dir, 'encoder.pkl')

joblib.dump(model, model_path)
joblib.dump(encoder, encoder_path)

print(f"Success! Files saved for offline deployment:")
print(f"- Model: {model_path}")
print(f"- Encoder: {encoder_path}")