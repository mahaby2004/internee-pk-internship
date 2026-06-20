import pandas as pd
import nltk

nltk.download('vader_lexicon', quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer

feedback_data = {
    'Intern_ID': ['I001','I002','I003','I004','I005',
                  'I006','I007','I008','I009','I010',
                  'I011','I012','I013','I014','I015'],
    'Feedback': [
        "I loved this internship! The mentors were amazing and supportive.",
        "The experience was okay. Nothing special but I learned a few things.",
        "Very disappointed. The tasks were unclear and mentors were unavailable.",
        "Great learning opportunity! I improved my Python skills significantly.",
        "It was fine. Some tasks were interesting, others felt pointless.",
        "Terrible experience. I felt ignored and received no feedback at all.",
        "I enjoyed working here. The team was friendly and projects were meaningful.",
        "Not what I expected. The internship lacked structure and guidance.",
        "Fantastic program! I gained real-world skills and made great connections.",
        "Average experience. Could be improved with better task descriptions.",
        "I feel this was a waste of time. Poor management and unclear goals.",
        "Excellent mentorship and well-organized tasks. Highly recommend!",
        "The program was decent but needed more hands-on projects.",
        "I loved every moment. Best internship I could have asked for!",
        "Somewhat useful but the communication was really poor throughout."
    ]
}

df = pd.DataFrame(feedback_data)

sia = SentimentIntensityAnalyzer()

def analyze_sentiment(text):
    scores = sia.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        label = 'Positive'
    elif compound <= -0.05:
        label = 'Negative'
    else:
        label = 'Neutral'
    return label, round(compound, 3)

results = df['Feedback'].apply(analyze_sentiment)
df['Sentiment'] = [r[0] for r in results]
df['Compound_Score'] = [r[1] for r in results]

print("=" * 70)
print("FEEDBACK SENTIMENT ANALYSIS")
print("=" * 70)

for _, row in df.iterrows():
    print(f"\n[{row['Intern_ID']}] {row['Sentiment']} (Score: {row['Compound_Score']})")
    print(f"  {row['Feedback'][:80]}")

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

summary = df['Sentiment'].value_counts()
total = len(df)

for sentiment, count in summary.items():
    pct = round(count / total * 100, 1)
    print(f"{sentiment}: {count} responses ({pct}%)")

avg_score = df['Compound_Score'].mean()
print(f"\nOverall Sentiment Score: {avg_score:.3f}")

if avg_score > 0.05:
    print("Program is generally well-received.")
elif avg_score < -0.05:
    print("Program needs significant improvement.")
else:
    print("Mixed reception. Further review recommended.")

print("\n" + "=" * 70)
print("NEGATIVE FEEDBACK — ACTION REQUIRED")
print("=" * 70)

negative = df[df['Sentiment'] == 'Negative']

for _, row in negative.iterrows():
    print(f"\nIntern {row['Intern_ID']} | Score: {row['Compound_Score']}")
    print(f"  Comment: {row['Feedback']}")
    print(f"  Action : Follow up for detailed feedback")

df.to_csv('sentiment_results.csv', index=False)
print("\nSaved to: sentiment_results.csv")