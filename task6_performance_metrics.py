import pandas as pd
import numpy as np
from datetime import datetime

data = {
    'Intern_ID':   ['I001','I002','I003','I004','I005','I006','I007','I008','I009','I010'],
    'Name':        ['Ali','Sara','Ahmed','Zara','Omar','Hina','Bilal','Nida','Kamil','Raza'],
    'Department':  ['IT','HR','IT','Finance','HR','IT','Finance','HR','IT','Finance'],
    'Tasks_Assigned':          [10,10,10,10,10,10,10,10,10,10],
    'Tasks_Completed':         [9, 6,10, 7, 5, 8, 9, 4,10, 7],
    'Avg_Days_Per_Task':       [2.1,4.5,1.8,3.2,5.0,2.8,2.0,6.1,1.5,3.8],
    'Quality_Score':           [8.5,6.0,9.5,7.0,5.5,8.0,9.0,4.5,9.8,7.5],
    'Mentor_Sessions_Attended':[8,4,10,6,3,7,9,2,10,6],
    'Mentor_Sessions_Total':   [10,10,10,10,10,10,10,10,10,10],
    'Feedback_Score':          [8,5,9,7,4,8,9,3,10,7]
}

df = pd.DataFrame(data)

df['Task_Completion_Rate'] = (df['Tasks_Completed'] / df['Tasks_Assigned'] * 100).round(1)
df['Mentor_Attendance_Rate'] = (df['Mentor_Sessions_Attended'] / df['Mentor_Sessions_Total'] * 100).round(1)

max_days = df['Avg_Days_Per_Task'].max()
df['Efficiency_Score'] = ((1 - df['Avg_Days_Per_Task'] / max_days) * 10).round(1)

df['Overall_Score'] = (
    df['Task_Completion_Rate'] / 10 * 0.40 +
    df['Quality_Score'] * 0.30 +
    df['Feedback_Score'] * 0.20 +
    df['Efficiency_Score'] * 0.10
).round(2)

def categorize(score):
    if score >= 8:
        return 'High Performer'
    elif score >= 6:
        return 'On Track'
    elif score >= 4:
        return 'Needs Support'
    else:
        return 'At Risk'

df['Performance_Category'] = df['Overall_Score'].apply(categorize)

month_year = datetime.now().strftime('%B %Y')

print("=" * 65)
print("MONTHLY INTERN PERFORMANCE REPORT")
print(f"Generated: {month_year}")
print("=" * 65)

for _, row in df.iterrows():
    print(f"\n{row['Name']} ({row['Intern_ID']}) — {row['Department']}")
    print(f"  Task Completion   : {row['Task_Completion_Rate']}%")
    print(f"  Quality Score     : {row['Quality_Score']}/10")
    print(f"  Mentor Attendance : {row['Mentor_Attendance_Rate']}%")
    print(f"  Efficiency Score  : {row['Efficiency_Score']}/10")
    print(f"  Overall Score     : {row['Overall_Score']}/10")
    print(f"  Status            : {row['Performance_Category']}")

print("\n" + "=" * 65)
print("DEPARTMENT SUMMARY")
print("=" * 65)

dept_summary = df.groupby('Department').agg(
    Avg_Score=('Overall_Score', 'mean'),
    Avg_Completion=('Task_Completion_Rate', 'mean'),
    Avg_Quality=('Quality_Score', 'mean'),
    Intern_Count=('Intern_ID', 'count')
).round(2)

print(dept_summary.to_string())

print("\n" + "=" * 65)
print("INTERNS NEEDING MENTOR ATTENTION")
print("=" * 65)

at_risk = df[df['Overall_Score'] < 6][['Name', 'Department', 'Overall_Score', 'Performance_Category']]

if len(at_risk) > 0:
    print(at_risk.to_string(index=False))
else:
    print("All interns performing satisfactorily.")

df.to_csv('performance_report.csv', index=False)
print("\nSaved to: performance_report.csv")