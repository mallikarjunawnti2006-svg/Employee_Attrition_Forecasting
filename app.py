import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# Page configuration
st.set_page_config(
    page_title="Employee Attrition Forecasting",
    page_icon="📊",
    layout="wide"
)


# Professional Dashboard Styling
st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(135deg, #0b1220, #111c30);
    color: #f1f5f9;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */
h1, h2, h3 {
    color: #38bdf8 !important;
    font-weight: 700 !important;
}

/* Paragraph text */
p, label, .stMarkdown {
    color: #dbeafe;
}

/* KPI metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17263d, #203752);
    border: 1px solid #25627a;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.25);
}

/* KPI labels */
[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

/* KPI values */
[data-testid="stMetricValue"] {
    color: #2dd4bf !important;
    font-size: 30px !important;
    font-weight: bold;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #101d30;
    border-right: 1px solid #25627a;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #0891b2, #0d9488);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: bold;
}

/* Button hover */
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #0f766e;
    color: white;
    border: 1px solid #5eead4;
}

/* Dataframe borders */
[data-testid="stDataFrame"] {
    border: 1px solid #25627a;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #25627a;
}

</style>
""", unsafe_allow_html=True)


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

# Available machine learning models
model_options = {
    "Random Forest": "models/attrition_model.pkl",
    "Random Forest with SMOTE": "models/smote_model.pkl",
    "Balanced Random Forest": "models/balanced_rf_model.pkl"
}

# Model selection
st.sidebar.divider()
st.sidebar.subheader("Model Selection")

selected_model = st.sidebar.selectbox(
    "Choose Machine Learning Model",
    list(model_options.keys())
)

# Load selected model
model = joblib.load(model_options[selected_model])

# Prepare test data
X = df.drop(columns=[
    "Attrition", "EmployeeNumber", "EmployeeCount",
    "Over18", "StandardHours"
])
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Evaluate selected model
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred, labels=["No", "Yes"])

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test, y_pred, pos_label="Yes", zero_division=0
)
recall = recall_score(
    y_test, y_pred, pos_label="Yes", zero_division=0
)
f1 = f1_score(
    y_test, y_pred, pos_label="Yes", zero_division=0
)

# Display selected model information
st.sidebar.divider()
st.sidebar.subheader("Model Information")
st.sidebar.write("Selected Model:", selected_model)

st.sidebar.divider()
st.sidebar.subheader("Model Performance")

st.sidebar.metric("Accuracy", f"{accuracy * 100:.2f}%")
st.sidebar.metric("Precision", f"{precision * 100:.2f}%")
st.sidebar.metric("Recall", f"{recall * 100:.2f}%")
st.sidebar.metric("F1 Score", f"{f1 * 100:.2f}%")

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

# Premium KPI Cards
st.markdown("## ✨ Workforce Overview")

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#164e63,#0891b2);
    padding:20px;border-radius:16px;border:1px solid #67e8f9;">
    <p style="color:#cffafe;font-size:15px;">👥 TOTAL EMPLOYEES</p>
    <h1 style="color:white;">{}</h1>
    <p style="color:#cffafe;">Workforce size</p>
    </div>
    """.format(total_employees), unsafe_allow_html=True)

with k2:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#7f1d1d,#dc2626);
    padding:20px;border-radius:16px;border:1px solid #fca5a5;">
    <p style="color:#fee2e2;font-size:15px;">📉 ATTRITION COUNT</p>
    <h1 style="color:white;">{}</h1>
    <p style="color:#fee2e2;">Employees left</p>
    </div>
    """.format(attrition_count), unsafe_allow_html=True)

with k3:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#78350f,#d97706);
    padding:20px;border-radius:16px;border:1px solid #fcd34d;">
    <p style="color:#fef3c7;font-size:15px;">📊 ATTRITION RATE</p>
    <h1 style="color:white;">{:.2f}%</h1>
    <p style="color:#fef3c7;">Turnover percentage</p>
    </div>
    """.format(attrition_rate), unsafe_allow_html=True)

with k4:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#14532d,#16a34a);
    padding:20px;border-radius:16px;border:1px solid #86efac;">
    <p style="color:#dcfce7;font-size:15px;">✅ ACTIVE EMPLOYEES</p>
    <h1 style="color:white;">{}</h1>
    <p style="color:#dcfce7;">Currently active</p>
    </div>
    """.format(active_employees), unsafe_allow_html=True)




# Premium Interactive Workforce Analytics
st.markdown("## 📈 Workforce Analytics")

chart1, chart2 = st.columns(2)

# Common chart theme
chart_theme = {
    "template": "plotly_dark",
    "paper_bgcolor": "#17263d",
    "plot_bgcolor": "#17263d",
    "font": {"color": "#e2e8f0"},
    "margin": dict(l=20, r=20, t=50, b=30)
}

with chart1:
    st.markdown("### 📊 Attrition Distribution")

    attrition_counts = (
        filtered_df["Attrition"]
        .value_counts()
        .rename_axis("Attrition")
        .reset_index(name="Employees")
    )

    fig1 = px.bar(
        attrition_counts,
        x="Attrition",
        y="Employees",
        color="Attrition",
        color_discrete_map={
            "No": "#22d3ee",
            "Yes": "#f97316"
        },
        text="Employees",
        title="Employee Attrition Overview"
    )

    fig1.update_layout(**chart_theme, showlegend=False)
    fig1.update_traces(textposition="outside")
    st.plotly_chart(fig1, use_container_width=True)

with chart2:
    st.markdown("### 🏢 Department-wise Attrition")

    department_attrition = filtered_df[
        filtered_df["Attrition"] == "Yes"
    ]

    department_counts = (
        department_attrition["Department"]
        .value_counts()
        .rename_axis("Department")
        .reset_index(name="Employees")
    )

    fig2 = px.bar(
        department_counts,
        x="Department",
        y="Employees",
        color="Employees",
        color_continuous_scale=["#0e7490", "#22d3ee"],
        text="Employees",
        title="Attrition by Department"
    )

    fig2.update_layout(**chart_theme)
    fig2.update_traces(textposition="outside")
    st.plotly_chart(fig2, use_container_width=True)



# Advanced Interactive HR Analytics

row1_col1, row1_col2 = st.columns(2)

with row1_col1:
    st.markdown("### ⏰ Overtime vs Attrition")

    overtime_data = (
        filtered_df.groupby(["OverTime", "Attrition"])
        .size()
        .reset_index(name="Employees")
    )

    fig3 = px.bar(
        overtime_data,
        x="OverTime",
        y="Employees",
        color="Attrition",
        barmode="group",
        color_discrete_map={
            "No": "#22d3ee",
            "Yes": "#f97316"
        },
        title="Overtime Impact on Attrition"
    )

    fig3.update_layout(**chart_theme)
    st.plotly_chart(fig3, use_container_width=True)

with row1_col2:
    st.markdown("### ⭐ Job Satisfaction")

    satisfaction_data = (
        filtered_df.groupby(["JobSatisfaction", "Attrition"])
        .size()
        .reset_index(name="Employees")
    )

    fig4 = px.bar(
        satisfaction_data,
        x="JobSatisfaction",
        y="Employees",
        color="Attrition",
        barmode="group",
        color_discrete_map={
            "No": "#22d3ee",
            "Yes": "#f97316"
        },
        title="Job Satisfaction vs Attrition"
    )

    fig4.update_layout(**chart_theme)
    st.plotly_chart(fig4, use_container_width=True)

row2_col1, row2_col2 = st.columns(2)

with row2_col1:
    st.markdown("### 👥 Age Group vs Attrition")

    age_data = (
        filtered_df.groupby(
            ["AgeGroup", "Attrition"], observed=True
        )
        .size()
        .reset_index(name="Employees")
    )

    fig5 = px.bar(
        age_data,
        x="AgeGroup",
        y="Employees",
        color="Attrition",
        barmode="group",
        color_discrete_map={
            "No": "#22d3ee",
            "Yes": "#f97316"
        },
        title="Age Group Analysis"
    )

    fig5.update_layout(**chart_theme)
    st.plotly_chart(fig5, use_container_width=True)

with row2_col2:
    st.markdown("### 🥧 Attrition Percentage")

    attrition_pie = (
        filtered_df["Attrition"]
        .value_counts()
        .rename_axis("Attrition")
        .reset_index(name="Employees")
    )

    fig6 = px.pie(
        attrition_pie,
        names="Attrition",
        values="Employees",
        hole=0.55,
        color="Attrition",
        color_discrete_map={
            "No": "#22d3ee",
            "Yes": "#f97316"
        },
        title="Employee Attrition Ratio"
    )

    fig6.update_layout(**chart_theme)
    fig6.update_traces(
        textinfo="percent+label",
        textfont_size=13
    )

    st.plotly_chart(fig6, use_container_width=True)



# Salary and Experience Analytics
st.markdown("## 💼 Salary & Experience Insights")

salary_col, experience_col = st.columns(2)

with salary_col:
    st.markdown("### 💰 Monthly Income by Department")

    income_data = (
        filtered_df.groupby("Department", as_index=False)
        ["MonthlyIncome"].mean()
    )

    fig_income = px.bar(
        income_data,
        x="Department",
        y="MonthlyIncome",
        color="Department",
        title="Average Monthly Income",
        text_auto=".2s"
    )

    fig_income.update_layout(**chart_theme)
    fig_income.update_traces(showlegend=False)

    st.plotly_chart(fig_income, width="stretch")

with experience_col:
    st.markdown("### 📅 Years at Company vs Attrition")

    experience_data = (
        filtered_df.groupby(
            ["YearsAtCompany", "Attrition"]
        ).size().reset_index(name="EmployeeCount")
    )

    fig_experience = px.line(
        experience_data,
        x="YearsAtCompany",
        y="EmployeeCount",
        color="Attrition",
        markers=True,
        title="Experience vs Attrition",
        color_discrete_map={
            "No": "#2dd4bf",
            "Yes": "#fb7185"
        }
    )

    fig_experience.update_layout(**chart_theme)

    st.plotly_chart(fig_experience, width="stretch")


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

    class_names = list(model.classes_)

    yes_probability = probabilities[class_names.index("Yes")] * 100
    no_probability = probabilities[class_names.index("No")] * 100

    st.markdown("## 🎯 Prediction Analysis")

    if prediction == "Yes":
        result_color = "#dc2626"
        result_icon = "⚠️"
        result_text = "Higher Attrition Probability"
    else:
        result_color = "#059669"
        result_icon = "✅"
        result_text = "Lower Attrition Probability"

    st.markdown(f"""
    <div style="
        background: linear-gradient(120deg, #17263d, #203752);
        border: 2px solid {result_color};
        border-radius: 18px;
        padding: 25px;
        text-align: center;
    ">
        <h2 style="color:white;">{result_icon} Prediction Result</h2>
        <h1 style="color:{result_color};">{result_text}</h1>
        <p style="color:#cbd5e1;font-size:17px;">
            Model classification: {prediction}
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Model Probability Estimates")

    prob_col1, prob_col2 = st.columns(2)

    with prob_col1:
        st.metric("📉 Attrition: Yes", f"{yes_probability:.2f}%")
        st.progress(float(yes_probability / 100))

    with prob_col2:
        st.metric("✅ Attrition: No", f"{no_probability:.2f}%")
        st.progress(float(no_probability / 100))

    st.caption(
        "These are model estimates, not guaranteed outcomes."
    )



# Premium Model Performance Section
st.divider()

st.markdown("## 🧠 Machine Learning Performance")
st.caption(f"{selected_model} model evaluation")

performance_col1, performance_col2 = st.columns([1, 2])

with performance_col1:
    st.markdown("### 📊 Model Metrics")
    st.metric("Accuracy", f"{accuracy * 100:.2f}%")
    st.metric("Precision", f"{precision * 100:.2f}%")
    st.metric("Recall", f"{recall * 100:.2f}%")
    st.metric("F1 Score", f"{f1 * 100:.2f}%")

with performance_col2:
    st.markdown("### Confusion Matrix")

    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#17263d")
    ax.set_facecolor("#17263d")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        linewidths=2,
        linecolor="#17263d",
        xticklabels=["No Attrition", "Attrition"],
        yticklabels=["No Attrition", "Attrition"],
        annot_kws={"size": 15, "weight": "bold"},
        ax=ax
    )

    ax.set_xlabel("Predicted", color="white", fontsize=12)
    ax.set_ylabel("Actual", color="white", fontsize=12)
    ax.tick_params(colors="white")
    ax.set_title(
        f"{selected_model} Confusion Matrix",
        color="white",
        fontsize=14,
        pad=15
    )

    st.pyplot(fig)
    plt.close(fig)



# Model Comparison
st.divider()
st.header("📊 Comparison of Machine Learning Models")

comparison_df = pd.read_csv("models/model_comparison.csv")

display_df = comparison_df.copy()

percentage_columns = [
    "Accuracy",
    "Attrition Precision",
    "Attrition Recall",
    "Attrition F1-score"
]

for column in percentage_columns:
    display_df[column] = display_df[column].apply(
        lambda value: f"{value * 100:.2f}%"
    )

st.dataframe(display_df, use_container_width=True)

st.caption(
    "Comparison of three machine learning models "
    "using the same test dataset."
)


st.divider()

st.markdown("""
<div style="text-align:center; padding:20px;
background:#17263d; border-radius:12px;">
    <h3 style="color:#38bdf8;">Employee Attrition Forecasting</h3>
    <p style="color:#94a3b8;">
        HR Analytics | Machine Learning | CSE-DS Mini Project
    </p>
</div>
""", unsafe_allow_html=True)
