import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import warnings

# Suppress minor warnings for clean output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# --- 1. CONFIGURATION ---
DATA_FILE = 'housing.csv' 
TARGET_COLUMN = 'median_house_value' 
RANDOM_SEED = 42

# --- 2. DATA LOADING & CLEANUP ---
try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print(f"\n--- ERROR ---")
    print(f"Error: The file '{DATA_FILE}' was not found.")
    print("--- EXITING ---")
    exit()

# Rename columns from the snippet for a cleaner DataFrame
df.columns = df.columns.str.lower()
df.rename(columns={'housing_r_total': 'total_rooms', 
                   'total_bed': 'total_bedrooms', 
                   'populatio': 'population', 
                   'househol': 'households',
                   'median_i': 'median_income',
                   'median_h': TARGET_COLUMN}, inplace=True)

# Separate features (X) and target (y)
X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

print("\n--- Data Loading Successful ---")
print(f"Dataset Shape: {df.shape}")


# --- 3. FEATURE ENGINEERING (FIXED: Performed on DataFrame before pipeline) ---
# This is a key requirement of the task: 'select important features'
epsilon = 1e-6
X['rooms_per_household'] = X['total_rooms'] / (X['households'] + epsilon)
X['bedrooms_per_room'] = X['total_bedrooms'] / (X['total_rooms'] + epsilon)
X['population_per_household'] = X['population'] / (X['households'] + epsilon)

print("--- Feature Engineering Complete ---")


# --- 4. DEFINE PREPROCESSING PIPELINE ---
# Updated list of features now includes the engineered ones
numerical_features = ['longitude', 'latitude', 'housing_median_age', 
                      'total_rooms', 'total_bedrooms', 'population', 
                      'households', 'median_income',
                      'rooms_per_household', 'bedrooms_per_room', 
                      'population_per_household']

categorical_features = ['ocean_proximity']

# 1. Numerical Pipeline: Impute (for missing values) and Scale
numerical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy="median")), 
    ('scaler', StandardScaler())
])

# 2. Categorical Pipeline: Encode
categorical_pipeline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Combine pipelines using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
    ],
    remainder='passthrough'
)

# --- 5. TRAIN/TEST SPLIT ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED
)

print("\n--- Data Split Information ---")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# --- 6. MODEL TRAINING ---
# Final Pipeline: Preprocessing + Model
final_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, 
                                        random_state=RANDOM_SEED, 
                                        n_jobs=-1, 
                                        max_features='sqrt')) 
])

print("\n--- Model Training Started (Random Forest Regressor) ---")
final_pipeline.fit(X_train, y_train)
print("--- Model Training Complete ---")

# --- 7. EVALUATION ---
# Make predictions on the test set
y_pred = final_pipeline.predict(X_test)

# Calculate Root Mean Squared Error (RMSE) for evaluation
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

# The target variable ('median_house_value') in the original dataset is usually 
# scaled/normalized to represent values in $100,000s.
# However, based on your output, your target column is likely NOT scaled.

# Therefore, the raw RMSE calculated is likely already in USD.
rmse_usd = rmse 

print("\n--- Model Evaluation (Accuracy) ---")
print(f"Model Used: Random Forest Regressor")
print(f"Root Mean Squared Error (RMSE): ${rmse_usd:,.2f} USD")
print(f"Interpretation: On average, the model's prediction is off by ${rmse_usd:,.2f} USD.")

