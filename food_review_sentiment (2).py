# ✅ Install these packages once in your terminal before running:
# pip install pandas matplotlib seaborn textblob
# python -m textblob.download_corpora

import pandas as pd
import random
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob

# ✅ Set plot style
sns.set(style="whitegrid")

# ✅ Generate Sample Data
rows = 1000

data = {
    "Review ID": [f"REV{str(i).zfill(5)}" for i in range(1, rows + 1)],
    "Customer Name": [f"Customer_{i}" for i in range(1, rows + 1)],
    "Review Text": [random.choice([
        "The food was excellent and delivered on time.",
        "Terrible experience! Food was cold and delivery was late.",
        "Good service but the food quality was average.",
        "Loved the pizza! Will order again.",
        "Not satisfied with the delivery time. Food was okay.",
        "Amazing biryani! Quick delivery and great taste.",
        "The delivery was on time, but the packaging was poor.",
        "Horrible experience. Will not recommend.",
        "The pasta was delightful. Delivery could be quicker.",
        "Exceptional service and great taste!"
    ]) for _ in range(rows)],
    "Rating": [random.randint(1, 5) for _ in range(rows)],
    "Order ID": [f"ORD{str(random.randint(1, 100)).zfill(5)}" for _ in range(rows)],
    "Restaurant Name": random.choices(
        ["Pizza Hut", "Domino's", "Burger King", "KFC", "Subway", "Barbeque Nation", "McDonald's"],
        k=rows
    )
}

df = pd.DataFrame(data)

# ✅ Save the dataset
file_name = "zomato_reviews_data.csv"
df.to_csv(file_name, index=False)

# ✅ Load the dataset
df = pd.read_csv("zomato_reviews_data.csv")

# ✅ View the first few records
print("Dataset Overview:")
print(df.head())

# ✅ Dataset Info
print("\nDataset Information:")
df.info()

# ✅ Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# ✅ Drop missing review texts
df.dropna(subset=["Review Text"], inplace=True)

# ✅ Sample after cleaning
print("\nCleaned Data Sample:")
print(df.head())

# ✅ Function to get sentiment polarity
def get_sentiment(text):
    analysis = TextBlob(text)
    return analysis.sentiment.polarity

# ✅ Apply sentiment analysis
df['Sentiment Polarity'] = df['Review Text'].apply(get_sentiment)

# ✅ Categorize the polarity
def categorize_sentiment(polarity):
    if polarity > 0:
        return 'Positive'
    elif polarity < 0:
        return 'Negative'
    else:
        return 'Neutral'

df['Sentiment Category'] = df['Sentiment Polarity'].apply(categorize_sentiment)

# ✅ Show sample sentiment
print("\nSentiment Analysis Sample:")
print(df[['Review Text', 'Sentiment Polarity', 'Sentiment Category']].head())

# ✅ Plot sentiment distribution
plt.figure(figsize=(8, 5))
sns.countplot(x='Sentiment Category', data=df, palette='coolwarm')
plt.title('Sentiment Distribution')
plt.xlabel('Sentiment Category')
plt.ylabel('Number of Reviews')
plt.show()

# ✅ Average sentiment polarity by rating
avg_sentiment_by_rating = df.groupby('Rating')['Sentiment Polarity'].mean()

plt.figure(figsize=(8, 5))
avg_sentiment_by_rating.plot(kind='bar', color='skyblue')
plt.title('Average Sentiment Polarity by Rating')
plt.xlabel('Rating')
plt.ylabel('Average Sentiment Polarity')
plt.show()

# ✅ Sentiment distribution by restaurant
sentiment_by_restaurant = df.groupby(['Restaurant Name', 'Sentiment Category']).size().unstack()

sentiment_by_restaurant.plot(kind='bar', stacked=True, figsize=(10, 6), colormap='viridis')
plt.title('Sentiment Trends by Restaurant')
plt.xlabel('Restaurant Name')
plt.ylabel('Number of Reviews')
plt.show()

# ✅ Restaurant with most positive/negative reviews
top_positive_restaurant = df[df['Sentiment Category'] == 'Positive']['Restaurant Name'].value_counts().idxmax()
top_negative_restaurant = df[df['Sentiment Category'] == 'Negative']['Restaurant Name'].value_counts().idxmax()

print(f"\nRestaurant with Most Positive Reviews: {top_positive_restaurant}")
print(f"Restaurant with Most Negative Reviews: {top_negative_restaurant}")

# ✅ Save processed dataset
processed_file_name = "processed_zomato_reviews_data.csv"
df.to_csv(processed_file_name, index=False)
print(f"\nProcessed data saved as {processed_file_name}")
