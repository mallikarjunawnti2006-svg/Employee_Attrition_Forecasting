
import pandas as pd

# Read the employee dataset
df = pd.read_csv("dataset/Employee dataset.csv")

# Display the first 5 rows
print("First 5 Employee Records:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Display attrition counts
print("\nAttrition Counts:")
print(df["Attrition"].value_counts())


import matplotlib.pyplot as plt
import seaborn as sns

# Graph 1: Attrition Distribution

sns.countplot(x="Attrition", data=df)

plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")

plt.show()


# Graph 2: Department-wise Attrition

attrition_data = df[df["Attrition"] == "Yes"]

sns.countplot(x="Department", data=attrition_data)

plt.title("Department-wise Employee Attrition")
plt.xlabel("Department")
plt.ylabel("Number of Employees Who Left")
plt.xticks(rotation=15)

plt.show()


# Graph 3: Overtime vs Attrition

sns.countplot(x="OverTime", hue="Attrition", data=df)

plt.title("Overtime vs Employee Attrition")
plt.xlabel("Overtime")
plt.ylabel("Number of Employees")
plt.legend(title="Attrition")

plt.show()


# Graph 4: Job Satisfaction vs Attrition

sns.countplot(x="JobSatisfaction", hue="Attrition", data=df)

plt.title("Job Satisfaction vs Employee Attrition")
plt.xlabel("Job Satisfaction Level")
plt.ylabel("Number of Employees")
plt.legend(title="Attrition")

plt.show()

# Graph 5: Age Group vs Attrition

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[18, 25, 35, 45, 55, 60],
    labels=["18-25", "26-35", "36-45", "46-55", "56-60"]
)

sns.countplot(x="AgeGroup", hue="Attrition", data=df)

plt.title("Age Group vs Employee Attrition")
plt.xlabel("Age Group")
plt.ylabel("Number of Employees")
plt.legend(title="Attrition")

plt.show()