import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\acer\desktop\projects\student.csv")

print(df.head())
print("Shape:", df.shape)
print(df.info())
print("Missing Values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
print(df.describe())

df['Marks'].hist()
plt.title("Student Marks")
plt.xlabel("Marks")
plt.ylabel("Students")
plt.show()

df.groupby('Department')['Marks'].mean().plot(kind='bar')
plt.title("Average Marks by Department")
plt.show()

plt.scatter(df['StudyHours'], df['Marks'])
plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()

df.boxplot(column='Marks')
plt.title("Marks Box Plot")
plt.show()

print("\nCorrelation Matrix:")
print(df[['StudyHours', 'Attendance', 'AssignmentScore', 'Marks']].corr())

print("\nDepartment Comparison:")
print(df.groupby('Department')['Marks'].agg(['count', 'mean', 'median']))

print("\nStudy Hours vs Marks:")
print(df['StudyHours'].corr(df['Marks']))

print("\nAttendance vs Marks:")
print(df['Attendance'].corr(df['Marks']))

Q1, Q3 = df['Marks'].quantile([0.25, 0.75])
IQR = Q3 - Q1
print("\nUnusual Observations:")
print(df[(df['Marks'] < Q1-1.5*IQR) | (df['Marks'] > Q3+1.5*IQR)])

print("\nFindings:")
print("1. Highest average marks:", df.groupby('Department')['Marks'].mean().idxmax())
print("2. Study hours and marks correlation:", df['StudyHours'].corr(df['Marks']))
print("3. Attendance and marks correlation:", df['Attendance'].corr(df['Marks']))
print("Limitation: Correlation does not prove causation.")
