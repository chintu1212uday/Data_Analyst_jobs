# Step 1 & 2: Problem Definition and Data Collection [cite: 31, 47, 52-57]
import pandas as pd

# Assume data is in a CSV file named data_analyst_jobs.csv
# You can download the dataset from the link provided in the document [cite: 5]
try:
    data = pd.read_csv("DataAnalyst.csv")
except FileNotFoundError:
    print("Error: 'DataAnalyst.csv' not found.")
    print("Please download the dataset and place it in the same directory as the script.")
    exit()

# Inspect the dataset
print("--- Initial Data Head ---")
print(data.head())
print("\n--- Initial Data Info ---")
data.info()


# Step 3: Exploratory Data Analysis (EDA) [cite: 58-88]
import matplotlib.pyplot as plt
import seaborn as sns

print("\n--- EDA: Checking for Duplicates ---")
print(f"Duplicate rows: {data.duplicated().sum()}") # [cite: 65]

print("\n--- EDA: General Statistics ---")
print(data.describe(include='all')) # [cite: 67]

print("\n--- EDA: Value Counts for Categorical Columns ---")
for col in ['Job Title', 'Type of ownership', 'Industry', 'Sector']: # [cite: 69]
    print(f"\nTop 5 values for {col}:")
    print(data[col].value_counts().head()) # [cite: 70]

# EDA Visualization 1: Salary Distribution [cite: 73, 77-82]
plt.figure(figsize=(10, 6))
sns.histplot(data['Salary Estimate'], kde=True, bins=20)
plt.title("Salary Estimate Distribution")
plt.xlabel("Salary")
plt.show()

# EDA Visualization 2: Ratings by Industry [cite: 83, 85-88]
plt.figure(figsize=(12, 8))
# Filtering out industries with very few data points for a cleaner plot
top_industries = data['Industry'].value_counts().nlargest(15).index
data_top_industries = data[data['Industry'].isin(top_industries)]
sns.boxplot(x='Industry', y='Rating', data=data_top_industries)
plt.xticks(rotation=90)
plt.title("Company Ratings by Top 15 Industries")
plt.tight_layout()
plt.show()


# Step 4: Data Cleaning [cite: 89, 95-107, 109, 112-122]
print("\n--- Data Cleaning: Handling Missing Values ---")
print("Missing values before cleaning:")
print(data.isnull().sum())

# Fill missing numerical values with the median [cite: 98]
data['Rating'].fillna(data['Rating'].median(), inplace=True)

# Drop columns with more than 30% missing data [cite: 99, 102]
threshold = len(data) * 0.7 # Corrected logic: thresh requires non-NA values
data.dropna(thresh=threshold, axis=1, inplace=True)

# Forward-fill categorical values [cite: 103-107]
categorical_cols = data.select_dtypes(include=['object']).columns
data[categorical_cols] = data[categorical_cols].fillna(method='ffill')

print("\nMissing values after cleaning:")
print(data.isnull().sum())

print("\n--- Data Cleaning: Standardizing Salary Data ---")
# Extract numerical values from 'Salary Estimate' text
# Note: This regex handles formats like '$50K-$100K'
salary_extracted = data['Salary Estimate'].str.extract(r'\$(\d+)K-\$(\d+)K')
data['Min Salary'] = pd.to_numeric(salary_extracted[0])
data['Max Salary'] = pd.to_numeric(salary_extracted[1])

# Compute average salary and fill any NaNs that result from parsing errors
data['Avg Salary'] = (data['Min Salary'] + data['Max Salary']) / 2 # [cite: 119]
data['Avg Salary'].fillna(data['Avg Salary'].median(), inplace=True)

# Drop old and intermediate salary columns [cite: 122]
data.drop(['Salary Estimate', 'Min Salary', 'Max Salary'], axis=1, inplace=True)
print("Created 'Avg Salary' column and dropped original salary columns.")


# Step 5: Feature Engineering [cite: 123-138]
print("\n--- Feature Engineering ---")
# Process Job Description for keywords (e.g., Python, Excel) [cite: 128-131]
data['Python'] = data['Job Description'].str.contains('Python', case=False, na=False).astype(int)
data['Excel'] = data['Job Description'].str.contains('Excel', case=False, na=False).astype(int)

# Create a tech skills score [cite: 132-133]
data['Tech_Skills'] = data['Python'] + data['Excel']
print("Created 'Tech_Skills' column based on keywords 'Python' and 'Excel'.")

# Extract city and state from location [cite: 136-138]
location_split = data['Location'].str.split(',', expand=True)
data['City'] = location_split[0]
data['State'] = location_split[1]
print("Split 'Location' into 'City' and 'State' columns.")


# Step 6: Statistics (Correlation Matrix) [cite: 139, 143-147]
# Select only numeric columns for correlation matrix
numeric_data = data.select_dtypes(include=['number'])
plt.figure(figsize=(12, 10))
sns.heatmap(numeric_data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix of Numeric Features")
plt.show()


# Step 7: Model Development [cite: 148]
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

print("\n--- Model Development ---")
# Define features (X) and target (y) [cite: 153-157]
# Note: 'Size' is categorical and needs encoding to be used as a feature.
# 'Founded' was dropped in the other script and may have missing values.
# We will use 'Rating' and 'Tech_Skills' as per the document's feature list.
features_to_use = ['Rating', 'Tech_Skills']

# Handling categorical feature 'Size'
# Using LabelEncoder for simplicity as shown in deployment example
le = LabelEncoder()
if 'Size' in data.columns and data['Size'].dtype == 'object':
    data['Size_encoded'] = le.fit_transform(data['Size'])
    features_to_use.append('Size_encoded')

X = data[features_to_use]
y = data['Avg Salary']

# Handle potential NaN values in target variable
y.fillna(y.median(), inplace=True)

# Train-test split [cite: 158-160]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split into training ({len(X_train)} rows) and testing ({len(X_test)} rows) sets.")

# Model Training [cite: 161, 166-168]
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Random Forest Regressor model trained.")

# Prediction and Evaluation [cite: 169-174]
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Model Evaluation -> MAE: {mae:.2f}, R2 Score: {r2:.2f}")


# Step 8: Deployment Example (Conceptual code for Streamlit) [cite: 175-187]
# To run this part, you would need to save it as a separate .py file (e.g., app.py)
# and run 'streamlit run app.py' from your terminal.
# You also need to have the trained 'model' and 'le' (LabelEncoder for Size) objects available.

"""
# --- streamlit_app.py ---
import streamlit as st
import pandas as pd
from sklearn.preprocessing import LabelEncoder
# Note: In a real app, you would load your saved model and encoder
# from joblib import load
# model = load('model.joblib')
# le = load('encoder.joblib')

st.title("Data Analyst Job Salary Prediction") # [cite: 180]

# User input [cite: 182-184]
rating = st.slider("Company Rating", 1.0, 5.0, 3.5, 0.1)
tech_skills = st.slider("Tech Skills Score (Python + Excel)", 0, 2, 1)

# You would need the original size categories to map the user's selection
# For this example, let's assume we have them
size_options = ['1 to 50 employees', '51 to 200 employees', '201 to 500 employees', '501 to 1000 employees']
size_selection = st.selectbox("Company Size", size_options)
# The LabelEncoder 'le' would need to be fitted on all possible 'Size' values
# size_encoded = le.transform([size_selection])[0]

# For demonstration, we'll use a placeholder for size encoding
size_encoded_placeholder = 2 # Placeholder for encoded size

# Predict button
if st.button("Predict Salary"):
    # Create feature array for prediction
    features = [[rating, tech_skills, size_encoded_placeholder]]
    
    # Prediction [cite: 186]
    # In a real app, you would use your loaded model:
    # prediction = model.predict(features)
    
    # For demonstration, we show a sample prediction
    prediction_placeholder = 75.5 # Placeholder for prediction result

    st.write(f"Predicted Average Salary: ${prediction_placeholder * 1000:,.2f} per year") # [cite: 187]

"""
print("\n--- Deployment Example ---")
print("The final section of the script (commented out) shows how to build a simple web app with Streamlit.")