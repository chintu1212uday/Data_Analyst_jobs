import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Data Analyst Professional Dashboard",
    page_icon="📊",
    layout="wide"
)

# Function to convert DataFrame to CSV for download
@st.cache_data
def convert_df_to_csv(df):
    return df.to_csv(index=False).encode('utf-8')

# Data Loading and Caching
@st.cache_data
def load_and_prepare_data(file_path):
    df = pd.read_csv(file_path)
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)
    
    # Process salary
    salary_extracted = df['Salary Estimate'].str.extract(r'\$(\d+)K-\$(\d+)K')
    df['MinSalary'] = pd.to_numeric(salary_extracted[0])
    df['MaxSalary'] = pd.to_numeric(salary_extracted[1])
    df['average_salary'] = (df['MinSalary'] + df['MaxSalary']) / 2
    df['average_salary'].fillna(df['average_salary'].median(), inplace=True)
    df['Rating'].fillna(df['Rating'].median(), inplace=True)

    # Prediction features
    df['Python'] = df['Job Description'].str.contains('Python', case=False, na=False).astype(int)
    df['Excel'] = df['Job Description'].str.contains('Excel', case=False, na=False).astype(int)
    df['Tech_Skills'] = df['Python'] + df['Excel']
    df.dropna(subset=['Size'], inplace=True)
    
    le = LabelEncoder()
    df['Size_encoded'] = le.fit_transform(df['Size'])
    
    return df, le

df_original, label_encoder = load_and_prepare_data("DataAnalyst.csv")

# Model Training Function
@st.cache_resource
def train_model(data):
    X = data[['Rating', 'Tech_Skills', 'Size_encoded']]
    y = data['average_salary']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

# --- Sidebar Filters ---
st.sidebar.title("Dashboard Controls")
app_mode = st.sidebar.radio("Choose a mode:", ["📊 Data Exploration", "🤖 Salary Prediction"])

# --- Main Dashboard ---
if app_mode == "📊 Data Exploration":
    st.title("📊 Data Analyst Jobs - Visual Exploration")
    
    # Chart selection in the sidebar
    chart_choice = st.sidebar.selectbox(
        "Select a Chart to Display:",
        [
            "Top Job Locations", "Average Salary by Sector", "Company Size Distribution",
            "Top 10 Job Titles", "Correlation Matrix"
        ]
    )

    st.markdown(f"### Now Showing: **{chart_choice}**")
    
    # Layout with columns for graph and data
    col1, col2 = st.columns([2, 1])

    with col1:
        # --- Chart Display Logic ---
        if chart_choice == "Top Job Locations":
            st.write("Graph of Top 10 Job Locations by Count")
            top_locations_df = df_original['Location'].value_counts().nlargest(10).reset_index()
            top_locations_df.columns = ['Location', 'Number of Jobs']
            fig = px.bar(top_locations_df, x='Number of Jobs', y='Location', orientation='h', color='Number of Jobs')
            st.plotly_chart(fig, use_container_width=True)
        
        elif chart_choice == "Average Salary by Sector":
            st.write("Graph of Average Salary for Top 10 Sectors")
            avg_salary_sector_df = df_original.groupby('Sector')['average_salary'].mean().sort_values(ascending=False).head(10).reset_index()
            fig, ax = plt.subplots()
            sns.barplot(data=avg_salary_sector_df, y='Sector', x='average_salary', ax=ax, palette="viridis")
            ax.set_xlabel("Average Salary ($K)")
            ax.set_ylabel("Sector")
            st.pyplot(fig)
            
        elif chart_choice == "Company Size Distribution":
            st.write("Pie Chart of Job Distribution by Company Size")
            size_counts_df = df_original['Size'].value_counts().reset_index()
            size_counts_df.columns = ['Size', 'Number of Jobs']
            fig = px.pie(size_counts_df, values='Number of Jobs', names='Size')
            st.plotly_chart(fig, use_container_width=True)

        elif chart_choice == "Top 10 Job Titles":
            st.write("Graph of Top 10 Most Common Job Titles")
            top_jobs_df = df_original['Job Title'].value_counts().head(10).reset_index()
            top_jobs_df.columns = ['Job Title', 'Count']
            fig, ax = plt.subplots()
            sns.barplot(data=top_jobs_df, y='Job Title', x='Count', ax=ax, palette="mako")
            st.pyplot(fig)

        elif chart_choice == "Correlation Matrix":
            st.write("Correlation Matrix of Numeric Features")
            numeric_df = df_original.select_dtypes(include=['number'])
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
            st.pyplot(fig)
            
    with col2:
        # --- Raw Data Display Logic ---
        st.write("### Chart Data")
        
        if chart_choice == "Top Job Locations":
            display_df = df_original['Location'].value_counts().nlargest(10).reset_index()
            display_df.columns = ['Location', 'Number of Jobs']
            st.dataframe(display_df, hide_index=True)
        
        elif chart_choice == "Average Salary by Sector":
            display_df = df_original.groupby('Sector')['average_salary'].mean().sort_values(ascending=False).head(10).reset_index()
            st.dataframe(display_df, hide_index=True)
            
        elif chart_choice == "Company Size Distribution":
            display_df = df_original['Size'].value_counts().reset_index()
            display_df.columns = ['Size', 'Number of Jobs']
            st.dataframe(display_df, hide_index=True)

        elif chart_choice == "Top 10 Job Titles":
            display_df = df_original['Job Title'].value_counts().head(10).reset_index()
            display_df.columns = ['Job Title', 'Count']
            st.dataframe(display_df, hide_index=True)

        elif chart_choice == "Correlation Matrix":
            st.write("Correlation data is shown directly on the heatmap.")
            display_df = df_original.select_dtypes(include=['number']).corr()
            st.dataframe(display_df)
            
        # Common Download Button
        csv = convert_df_to_csv(display_df)
        st.download_button(
           label="Download this data as CSV",
           data=csv,
           file_name=f'{chart_choice.replace(" ", "_").lower()}_data.csv',
           mime='text/csv',
        )

elif app_mode == "🤖 Salary Prediction":
    st.title("🤖 Data Analyst Job Salary Predictor")
    st.write("Fill in the details below to predict the average salary for a Data Analyst role.")
    
    model = train_model(df_original)
    
    rating = st.slider("Company Rating", min_value=1.0, max_value=5.0, value=3.5, step=0.1)
    tech_skills = st.slider("Tech Skills Score (Python/Excel)", min_value=0, max_value=2, value=1)
    
    size_options = df_original['Size'].unique()
    size_selection = st.selectbox("Company Size", options=size_options)
    
    if st.button("Predict Salary"):
        size_encoded = label_encoder.transform(np.array([size_selection]))[0]
        input_features = [[rating, tech_skills, size_encoded]]
        prediction = model.predict(input_features)
        
        st.subheader("Predicted Average Salary:")
        st.success(f"${prediction[0]*1000:,.2f} per year")