# ==========================================
# 🧠 Crime Prediction Model Trainer (Final Version)
# ==========================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1️⃣ Load the Dataset
# ==========================================
print("Loading dataset...")
df = pd.read_csv('crime_dataset_india.csv')

# ==========================================
# 2️⃣ Data Preprocessing
# ==========================================
print("Data preprocessing...")

# Convert date/time columns
df['Date Reported'] = pd.to_datetime(df['Date Reported'], dayfirst=True, errors='coerce')
df['Date of Occurrence'] = pd.to_datetime(df['Date of Occurrence'], dayfirst=True, errors='coerce')
df['Time of Occurrence'] = pd.to_datetime(df['Time of Occurrence'], dayfirst=True, errors='coerce')

# Drop bad rows
df = df.dropna(subset=['Date Reported', 'Date of Occurrence', 'Time of Occurrence'])

# Extract time-based features
df['Reported_Hour'] = df['Date Reported'].dt.hour
df['Reported_DayOfWeek'] = df['Date Reported'].dt.dayofweek
df['Reported_Month'] = df['Date Reported'].dt.month
df['Occurrence_Hour'] = df['Time of Occurrence'].dt.hour
df['Occurrence_DayOfWeek'] = df['Date of Occurrence'].dt.dayofweek
df['Occurrence_Month'] = df['Date of Occurrence'].dt.month
df['Reporting_Delay_Hours'] = (df['Date Reported'] - df['Date of Occurrence']).dt.total_seconds() / 3600

# Handle missing values
df['Weapon Used'].fillna('Unknown', inplace=True)
df['Victim Age'].fillna(df['Victim Age'].median(), inplace=True)

# Convert Case Closed → binary text
df['Case Closed'] = df['Case Closed'].apply(lambda x: 'Yes' if x == 'Yes' else 'No')

# ==========================================
# 3️⃣ Encode Categorical Variables
# ==========================================
label_encoders = {}
categorical_columns = ['City', 'Victim Gender', 'Weapon Used', 'Crime Domain', 'Case Closed']

for col in categorical_columns:
    le = LabelEncoder()
    df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Encode target variable (crime type)
crime_le = LabelEncoder()
df['Crime_Type_encoded'] = crime_le.fit_transform(df['Crime Description'])

crime_types_reverse = {i: crime for i, crime in enumerate(crime_le.classes_)}
print(f"✅ Found {len(crime_types_reverse)} unique crime types.")

# ==========================================
# 4️⃣ Feature Selection
# ==========================================
features = [
    'Victim Age', 'Police Deployed', 'Reported_Hour', 'Reported_DayOfWeek', 
    'Reported_Month', 'Occurrence_Hour', 'Occurrence_DayOfWeek', 'Occurrence_Month',
    'Reporting_Delay_Hours', 'City_encoded', 'Victim Gender_encoded', 
    'Weapon Used_encoded', 'Crime Domain_encoded', 'Case Closed_encoded'
]

X = df[features]
y = df['Crime_Type_encoded']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# 5️⃣ Scale Numerical Features
# ==========================================
scaler = StandardScaler()
numerical_cols = ['Victim Age', 'Police Deployed', 'Reporting_Delay_Hours', 'Reported_Hour', 'Occurrence_Hour']
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# ==========================================
# 6️⃣ Train & Compare Models
# ==========================================
print("\nTraining and comparing models...")

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=20, min_samples_split=5,
        min_samples_leaf=2, random_state=42, class_weight='balanced'
    )
}

results = {}

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=crime_le.classes_))

# ==========================================
# 7️⃣ Compare and Choose the Best Model
# ==========================================
print("\n📊 Model Performance Summary:")
for name, acc in results.items():
    print(f"• {name}: {acc:.4f}")

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print(f"\n🏆 Best Model: {best_model_name} (Accuracy = {results[best_model_name]:.4f})")

# ==========================================
# 8️⃣ Save Best Model and Encoders
# ==========================================
print("\n💾 Saving model and preprocessing files...")

joblib.dump(best_model, 'crime_prediction_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoders, 'label_encoders.pkl')
joblib.dump(crime_le, 'crime_label_encoder.pkl')

# Save feature lists
with open('feature_names.txt', 'w') as f:
    for feature in features:
        f.write(feature + '\n')

with open('numerical_columns.txt', 'w') as f:
    for col in numerical_cols:
        f.write(col + '\n')

print("\n✅ Training complete! Files saved successfully:")
print("- crime_prediction_model.pkl (Best ML model)")
print("- scaler.pkl (Feature scaler)")
print("- label_encoders.pkl (Encoders for categorical data)")
print("- crime_label_encoder.pkl (Crime type encoder)")
print("- feature_names.txt (Feature list)")
print("- numerical_columns.txt (Numeric columns list)")

# ==========================================
# 9️⃣ Optional Test Prediction
# ==========================================
