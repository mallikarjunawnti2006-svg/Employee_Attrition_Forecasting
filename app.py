import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# Page configuration
st.set_page_config(
    page_title="Employee Attrition Forecasting",
    page_icon="📊",
    layout="wide"
)

# Main title
st.title("📊 Employee Attrition Forecasting")
st.markdown("### HR Analytics & Machine Learning Dashboard")
st.caption("Data-driven insights into employee attrition patterns")
st.divider()


# Introduction
st.write(
    "This project analyzes employee data using HR analytics "
    "and machine learning techniques."
)

# Load dataset
df = pd.read_csv("dataset/Employee dataset.csv")
# Load Machine Learning Model
model = joblib.load("models/attrition_model.pkl")
# Model Performance
X = df.drop(columns=["Attrition", "EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"])
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred, labels=["No", "Yes"])

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="Yes", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="Yes", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="Yes", zero_division=0)

# Model Information in Sidebar
st.sidebar.divider()
st.sidebar.subheader("Model Information")
st.sidebar.metric("Model Used", "Random Forest")
st.sidebar.metric("Test Accuracy", "83.33%")

st.sidebar.divider()
st.sidebar.subheader("Model Performance")

st.sidebar.metric("Accuracy", f"{accuracy * 100:.2f}%")
st.sidebar.metric("Precision", f"{precision * 100:.2f}%")
st.sidebar.metric("Recall", f"{recall * 100:.2f}%")
st.sidebar.metric("F1 Score", f"{f1 * 100:.2f}%")

# Display dataset
st.subheader("Employee Dataset")
st.dataframe(df.head(10))



# Create Age Groups
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[18, 25, 35, 45, 55, 60],
    labels=["18-25", "26-35", "36-45", "46-55", "56-60"]
)


# Sidebar Filters
st.sidebar.header("Dashboard Filters")

department_filter = st.sidebar.selectbox(
    "Select Department",
    ["All Departments"] + list(df["Department"].unique())
)

attrition_filter = st.sidebar.selectbox(
    "Select Attrition Status",
    ["All", "Yes", "No"]
)

filtered_df = df.copy()

if department_filter != "All Departments":
    filtered_df = filtered_df[filtered_df["Department"] == department_filter]

if attrition_filter != "All":
    filtered_df = filtered_df[filtered_df["Attrition"] == attrition_filter]


# KPI Dashboard
st.subheader("Employee Overview")
total_employees = len(filtered_df)
attrition_count = (filtered_df["Attrition"] == "Yes").sum()
active_employees = (filtered_df["Attrition"] == "No").sum()

if total_employees > 0:
    attrition_rate = (attrition_count / total_employees) * 100
else:
    attrition_rate = 0
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Employees", total_employees)
col2.metric("Attrition Count", attrition_count)
col3.metric("Attrition Rate", f"{attrition_rate:.2f}%")
col4.metric("Active Employees", active_employees)


# Graph 1: Attrition Distribution

st.subheader("Attrition Distribution")

attrition_counts = filtered_df["Attrition"].value_counts()

st.bar_chart(attrition_counts)


# Graph 2: Department-wise Attrition

st.subheader("Department-wise Attrition")

department_attrition = filtered_df[df["Attrition"] == "Yes"]

department_counts = department_attrition["Department"].value_counts()

st.bar_chart(department_counts)


# Graph 3: Overtime vs Attrition

st.subheader("Overtime vs Attrition")

overtime_data = filtered_df.groupby(["OverTime", "Attrition"]).size().unstack()

st.bar_chart(overtime_data)


# Graph 4: Job Satisfaction vs Attrition

st.subheader("Job Satisfaction vs Attrition")

satisfaction_data = filtered_df.groupby(["JobSatisfaction", "Attrition"]).size().unstack()

st.bar_chart(satisfaction_data)


# Graph 5: Age Group vs Attrition

st.subheader("Age Group vs Attrition")

age_data = filtered_df.groupby(["AgeGroup", "Attrition"], observed=True).size().unstack()

st.bar_chart(age_data)


# Graph 6: Attrition Percentage

import matplotlib.pyplot as plt

st.subheader("Attrition Percentage")

attrition_pie = filtered_df["Attrition"].value_counts()

fig, ax = plt.subplots()
ax.pie(attrition_pie, labels=attrition_pie.index, autopct="%1.1f%%")
ax.set_title("Employee Attrition Percentage")

st.pyplot(fig)

# Graph 7: Monthly Income by Department

st.subheader("Monthly Income by Department")

income_data = filtered_df.groupby("Department")["MonthlyIncome"].mean()

st.bar_chart(income_data)


# Graph 8: Years at Company vs Attrition

st.subheader("Years at Company vs Attrition")

experience_data = filtered_df.groupby(
    ["YearsAtCompany", "Attrition"]
).size().unstack()

st.line_chart(experience_data)


# Project Conclusion

st.divider()

st.subheader("Project Conclusion")

st.write("""
This project analyzes employee attrition using HR analytics
and machine learning techniques.

The dashboard helps understand:
- Employee attrition patterns.
- Department-wise employee turnover.
- The relationship between overtime and attrition.
- Job satisfaction and employee retention.
- Employee experience and monthly income.

Machine learning models are also used to study and predict
attrition patterns based on historical employee data.
""")

st.caption("Employee Attrition Forecasting | CSE-DS Mini Project")


# Machine Learning Prediction

st.divider()
st.header("Employee Attrition Prediction")

st.write("Enter employee details to predict attrition patterns.")

# Employee Details
with st.form("prediction_form"):

    st.subheader("Personal Information")

    age = st.number_input("Age", 18, 60, 30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox(
        "Marital Status", ["Single", "Married", "Divorced"]
    )
    education = st.selectbox("Education", [1, 2, 3, 4, 5])
    education_field = st.selectbox(
        "Education Field",
        ["Life Sciences", "Medical", "Marketing",
         "Technical Degree", "Other", "Human Resources"]
    )

    st.subheader("Job Information")

    department = st.selectbox(
        "Department",
        ["Sales", "Research & Development", "Human Resources"]
    )

    job_role = st.selectbox(
        "Job Role",
        ["Sales Executive", "Research Scientist",
         "Laboratory Technician", "Manufacturing Director",
         "Healthcare Representative", "Manager",
         "Sales Representative", "Research Director",
         "Human Resources"]
    )

    business_travel = st.selectbox(
        "Business Travel",
        ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
    )

    job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])
    job_involvement = st.selectbox("Job Involvement", [1, 2, 3, 4])
    job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4])
    environment_satisfaction = st.selectbox(
        "Environment Satisfaction", [1, 2, 3, 4]
    )
    relationship_satisfaction = st.selectbox(
        "Relationship Satisfaction", [1, 2, 3, 4]
    )
    performance_rating = st.selectbox("Performance Rating", [1, 2, 3, 4])
    work_life_balance = st.selectbox("Work Life Balance", [1, 2, 3, 4])

    st.subheader("Salary and Experience")

    daily_rate = st.number_input("Daily Rate", 100, 1500, 800)
    hourly_rate = st.number_input("Hourly Rate", 10, 100, 65)
    monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000)
    monthly_rate = st.number_input("Monthly Rate", 1000, 27000, 14000)
    percent_salary_hike = st.number_input(
        "Percent Salary Hike", 10, 25, 15
    )
    stock_option_level = st.selectbox("Stock Option Level", [0, 1, 2, 3])

    total_working_years = st.number_input(
        "Total Working Years", 0, 40, 8
    )
    years_at_company = st.number_input("Years At Company", 0, 40, 5)
    years_in_current_role = st.number_input(
        "Years In Current Role", 0, 20, 3
    )
    years_since_last_promotion = st.number_input(
        "Years Since Last Promotion", 0, 20, 1
    )
    years_with_curr_manager = st.number_input(
        "Years With Current Manager", 0, 20, 3
    )

    num_companies_worked = st.number_input(
        "Number of Companies Worked", 0, 20, 2
    )
    training_times_last_year = st.number_input(
        "Training Times Last Year", 0, 10, 3
    )
    distance_from_home = st.number_input(
        "Distance From Home", 1, 30, 10
    )

    over_time = st.selectbox("OverTime", ["Yes", "No"])
    daily_hours = st.number_input("Daily Hours", 0, 24, 8)

    predict_button = st.form_submit_button("Predict Attrition")



if predict_button:

    input_data = pd.DataFrame([{
        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance_from_home,
        "Education": education,
        "EducationField": education_field,
        "EnvironmentSatisfaction": environment_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies_worked,
        "OverTime": over_time,
        "PercentSalaryHike": percent_salary_hike,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": relationship_satisfaction,
        "StockOptionLevel": stock_option_level,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times_last_year,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_current_role,
        "YearsSinceLastPromotion": years_since_last_promotion,
        "YearsWithCurrManager": years_with_curr_manager
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    class_names = model.classes_

    yes_probability = probabilities[list(class_names).index("Yes")] * 100
    no_probability = probabilities[list(class_names).index("No")] * 100

    st.subheader("Prediction Result")

    if prediction == "Yes":
        st.warning("Model prediction: Attrition = Yes")
    else:
        st.success("Model prediction: Attrition = No")

    st.write("Model probability estimates")
    st.metric("Attrition Yes", f"{yes_probability:.2f}%")
    st.metric("Attrition No", f"{no_probability:.2f}%")

    st.caption(
        "These are model probability estimates, not guaranteed outcomes."
    )


# Confusion Matrix Visualization
st.divider()
st.subheader("Confusion Matrix")

import matplotlib.pyplot as plt
import seaborn as sns

fig, ax = plt.subplots(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Attrition", "Attrition"],
    yticklabels=["No Attrition", "Attrition"],
    ax=ax
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Random Forest Confusion Matrix")

st.pyplot(fig)
plt.close(fig)