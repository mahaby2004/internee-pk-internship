import pandas as pd
import numpy as np

np.random.seed(42)
n_users = 200

data = {
    'Session_ID': [f'S{str(i).zfill(4)}' for i in range(1, n_users + 1)],
    'Landing_Page': np.random.choice(
        ['Homepage', 'Programs Page', 'Application Form', 'About Us'],
        n_users, p=[0.5, 0.25, 0.15, 0.10]
    ),
    'Time_Spent_Seconds': np.random.randint(10, 600, n_users),
    'Pages_Visited': np.random.randint(1, 8, n_users),
    'Device': np.random.choice(
        ['Mobile', 'Desktop', 'Tablet'],
        n_users, p=[0.55, 0.35, 0.10]
    ),
    'Completed_Application': np.random.choice([1, 0], n_users, p=[0.30, 0.70]),
    'Exit_Page': np.random.choice(
        ['Homepage', 'Programs Page', 'Application Form',
         'Eligibility Check', 'Document Upload', 'Confirmation'],
        n_users, p=[0.20, 0.25, 0.30, 0.10, 0.10, 0.05]
    )
}

df = pd.DataFrame(data)

print("=" * 60)
print("APPLICANT BEHAVIOR ANALYSIS")
print("=" * 60)
print(f"Total Sessions: {n_users}\n")

funnel_steps = ['Homepage', 'Programs Page', 'Application Form',
                'Eligibility Check', 'Document Upload', 'Confirmation']

print("=" * 60)
print("APPLICATION FUNNEL")
print("=" * 60)
print(f"{'Step':<25} {'Users':>8} {'Drop-Off':>10}")
print("-" * 45)

prev_count = n_users
for step in funnel_steps:
    step_index = funnel_steps.index(step)
    remaining_steps = funnel_steps[step_index:]
    users_at_step = df[df['Exit_Page'].isin(remaining_steps)].shape[0]
    dropoff = ((prev_count - users_at_step) / prev_count * 100) if prev_count > 0 else 0
    bar = 'x' * int(users_at_step / n_users * 30)
    print(f"{step:<25} {users_at_step:>8} {dropoff:>9.1f}%  {bar}")
    prev_count = users_at_step

exit_counts = df['Exit_Page'].value_counts()
biggest_dropoff = exit_counts.idxmax()

print("\n" + "=" * 60)
print("BOTTLENECK")
print("=" * 60)
print(f"Most common exit point : {biggest_dropoff}")

exit_count_val = exit_counts[biggest_dropoff]
exit_pct = exit_count_val / n_users * 100
print(f"Users lost here        : {exit_count_val} ({exit_pct:.1f}%)")
print(f"Recommendation         : Simplify the {biggest_dropoff} step")

print("\n" + "=" * 60)
print("CONVERSION BY DEVICE")
print("=" * 60)

device_analysis = df.groupby('Device').agg(
    Total_Sessions=('Session_ID', 'count'),
    Completed=('Completed_Application', 'sum'),
    Avg_Time_Sec=('Time_Spent_Seconds', 'mean')
).round(1)

device_analysis['Conversion_Rate_%'] = (
    device_analysis['Completed'] / device_analysis['Total_Sessions'] * 100
).round(1)

print(device_analysis.to_string())

print("\n" + "=" * 60)
print("OVERALL ENGAGEMENT")
print("=" * 60)

avg_time = df['Time_Spent_Seconds'].mean()
avg_pages = df['Pages_Visited'].mean()
conversion = df['Completed_Application'].mean() * 100

print(f"Avg Time on Site  : {avg_time:.0f} sec ({avg_time/60:.1f} min)")
print(f"Avg Pages Visited : {avg_pages:.1f}")
print(f"Conversion Rate   : {conversion:.1f}%")

if conversion < 20:
    print("\nConversion is low. Recommended fixes:")
    print("  1. Simplify the application form")
    print("  2. Add a progress bar")
    print("  3. Optimize for mobile")
    print("  4. Reduce required document uploads")
elif conversion < 40:
    print("\nModerate conversion. Focus on mobile optimization.")
else:
    print("\nStrong conversion rate.")

df.to_csv('behavior_analysis.csv', index=False)
print("\nSaved to: behavior_analysis.csv")