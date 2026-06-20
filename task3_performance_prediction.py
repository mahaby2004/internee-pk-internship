import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

data = {
    'Attendance_Percent': [95, 60, 80, 40, 90, 55, 75, 85, 30, 70,
                           92, 45, 88, 65, 50, 78, 95, 38, 82, 61],
    'Tasks_Submitted':    [9, 4, 7, 2, 8, 3, 6, 8, 1, 5,
                           9, 3, 8, 5, 4, 7, 10, 2, 7, 4],
    'Feedback_Score':     [8, 4, 7, 3, 9, 4, 6, 8, 2, 5,
                           9, 3, 8, 6, 4, 7, 9, 2, 7, 5],
    'Performance':        [1, 0, 1, 0, 1, 0, 1, 1, 0, 0,
                           1, 0, 1, 0, 0, 1, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

X = df[['Attendance_Percent', 'Tasks_Submitted', 'Feedback_Score']]
y = df['Performance']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("=" * 50)
print("MODEL ACCURACY REPORT")
print("=" * 50)
print(classification_report(y_test, y_pred, target_names=["Dropped", "Completed"]))

feature_importance = pd.Series(
    model.feature_importances_,
    index=['Attendance_Percent', 'Tasks_Submitted', 'Feedback_Score']
).sort_values(ascending=False)

print("=" * 50)
print("KEY SUCCESS FACTORS")
print("=" * 50)
print(feature_importance)

new_intern = pd.DataFrame({
    'Attendance_Percent': [85],
    'Tasks_Submitted': [7],
    'Feedback_Score': [6]
})

prediction = model.predict(new_intern)
probability = model.predict_proba(new_intern)

print("\n" + "=" * 50)
print("NEW INTERN PREDICTION")
print("=" * 50)
print(f"Predicted Outcome : {'Will Complete' if prediction[0] == 1 else 'At Risk'}")
print(f"Success Probability: {probability[0][1]*100:.1f}%")

if probability[0][1] >= 0.7:
    print("Mentor Guidance: Intern on track. Maintain check-ins.")
elif probability[0][1] >= 0.4:
    print("Mentor Guidance: Increase mentor meetings.")
else:
    print("Mentor Guidance: Immediate intervention needed.")