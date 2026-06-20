import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

normal_apps = {
    'Time_To_Submit_Seconds':    np.random.randint(180, 600, 95),
    'Submissions_From_Same_IP':  np.random.randint(1, 3, 95),
    'Empty_Fields':              np.random.randint(0, 3, 95),
    'Account_Age_Days':          np.random.randint(30, 500, 95),
    'Suspicious_Email':          np.random.choice([0, 1], 95, p=[0.95, 0.05])
}

fraud_apps = {
    'Time_To_Submit_Seconds':   [8, 5, 12, 9, 6],
    'Submissions_From_Same_IP': [15, 20, 12, 18, 25],
    'Empty_Fields':             [7, 8, 6, 9, 7],
    'Account_Age_Days':         [1, 2, 1, 3, 1],
    'Suspicious_Email':         [1, 1, 1, 1, 1]
}

df = pd.concat([pd.DataFrame(normal_apps), pd.DataFrame(fraud_apps)], ignore_index=True)

features = ['Time_To_Submit_Seconds', 'Submissions_From_Same_IP',
            'Empty_Fields', 'Account_Age_Days', 'Suspicious_Email']

X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

iso = IsolationForest(contamination=0.05, random_state=42)
df['IF_Flag'] = iso.fit_predict(X_scaled)
df['IF_Result'] = df['IF_Flag'].map({1: 'Normal', -1: 'SUSPICIOUS'})

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)
fraud_cluster = df['Cluster'].value_counts().idxmin()
df['KMeans_Result'] = df['Cluster'].apply(lambda x: 'SUSPICIOUS' if x == fraud_cluster else 'Normal')

df['FINAL_FLAG'] = df.apply(
    lambda row: 'ALERT' if row['IF_Result'] == 'SUSPICIOUS' or row['KMeans_Result'] == 'SUSPICIOUS' else 'Clear',
    axis=1
)

flagged = df[df['FINAL_FLAG'] == 'ALERT']

print("=" * 55)
print("FRAUD DETECTION RESULTS")
print("=" * 55)
print(f"Total Applications : {len(df)}")
print(f"Flagged Suspicious : {len(flagged)}")
print(f"Cleared Normal     : {len(df) - len(flagged)}")

print("\n" + "=" * 55)
print("FLAGGED APPLICATIONS")
print("=" * 55)
print(flagged[features].to_string())

print("\n" + "=" * 55)
print("AUTOMATED ALERTS")
print("=" * 55)
for idx, row in flagged.iterrows():
    app_num = idx + 1
    print(f"\nALERT — Application {app_num}")
    print(f"  Submitted in   : {row['Time_To_Submit_Seconds']} seconds")
    print(f"  Same IP count  : {row['Submissions_From_Same_IP']}")
    print(f"  Empty fields   : {row['Empty_Fields']}")
    print(f"  Account age    : {row['Account_Age_Days']} day(s)")
    print(f"  Action         : Manual review required")