import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import re

print("="*60)
print("TRAINING FAKE NEWS CLASSIFIER MODEL")
print("="*60)

# Set random seed for reproducibility
np.random.seed(42)

# Generate synthetic news dataset
print("\n✓ Generating synthetic news dataset...")

# Real news examples (simplified for demo)
real_news = [
    "The stock market closed higher today with major indices gaining ground",
    "Scientists discover new species of deep sea fish in Pacific Ocean",
    "Local community raises funds for new school library",
    "Government announces new infrastructure development plan",
    "Research shows regular exercise improves mental health",
    "New technology promises to reduce carbon emissions significantly",
    "International summit addresses climate change concerns",
    "Study reveals benefits of Mediterranean diet for heart health",
    "City council approves budget for public transportation expansion",
    "University researchers develop innovative water purification system",
    "Hospital implements new patient care protocols successfully",
    "Archaeological team uncovers ancient artifacts at historic site",
    "Economic report indicates steady growth in manufacturing sector",
    "Education department introduces new STEM curriculum",
    "Wildlife conservation efforts show positive results in region",
    "Renewable energy project receives government funding approval",
    "Medical breakthrough offers new treatment for rare disease",
    "Transportation department completes major highway renovation",
    "Agricultural experts recommend sustainable farming practices",
    "Technology company announces expansion and job creation",
    "Public health campaign promotes vaccination awareness",
    "Environmental study monitors local air quality improvements",
    "Sports team celebrates championship victory in finals",
    "Cultural festival attracts thousands of visitors downtown",
    "Business leaders discuss economic recovery strategies"
]

# Fake news examples (with typical fake news characteristics)
fake_news = [
    "SHOCKING: Scientists prove earth is flat, government covers up truth!!!",
    "BREAKING: Celebrity reveals aliens are living among us secretly",
    "UNBELIEVABLE: New study claims drinking coffee cures all diseases",
    "ALERT: Government plans to ban all social media next week!!!",
    "EXPOSED: Doctors don't want you to know this one weird trick",
    "URGENT: Conspiracy uncovered, mainstream media hiding the truth",
    "AMAZING: Billionaire gives away fortune, click here to get yours",
    "SCANDAL: Politicians secretly control weather patterns worldwide",
    "REVEALED: Ancient civilization had smartphones and internet access",
    "WARNING: This common food is actually poisonous, experts shocked",
    "BREAKING: Time traveler from 2050 reveals shocking future events",
    "INCREDIBLE: Man eats only pizza for year, becomes healthiest person",
    "EXPOSED: Vaccines contain mind control chips, insider reveals all",
    "SHOCKING: Moon landing was fake, new evidence proves it definitely",
    "ALERT: Drinking water causes cancer, study shows conclusively today",
    "REVEALED: Celebrities are actually robots controlled by corporations",
    "BREAKING: Scientists discover portal to parallel universe yesterday",
    "UNBELIEVABLE: This miracle cure eliminates aging process completely",
    "SCANDAL: Government hiding existence of mermaids in ocean depths",
    "EXPOSED: Schools secretly teaching children witchcraft and magic",
    "WARNING: Cell phones cause instant death, doctors confirm urgently",
    "SHOCKING: Dinosaurs still alive, hidden in remote jungle locations",
    "BREAKING: Eating ice cream makes you live forever, proven fact",
    "REVEALED: Weather forecasts are all fake, meteorologists admit finally",
    "ALERT: Breathing oxygen is harmful, scientists discover shocking truth"
]

# Expand dataset by creating variations
def create_variations(texts, label, count=20):
    data = []
    for _ in range(count):
        text = np.random.choice(texts)
        # Add some random noise
        words = text.split()
        if len(words) > 5 and np.random.random() > 0.5:
            # Shuffle a bit
            idx1, idx2 = np.random.choice(len(words), 2, replace=False)
            words[idx1], words[idx2] = words[idx2], words[idx1]
        text = ' '.join(words)
        data.append({'text': text, 'label': label})
    return data

# Create expanded dataset
real_data = create_variations(real_news, 0, 100)
fake_data = create_variations(fake_news, 1, 100)

all_data = real_data + fake_data
df = pd.DataFrame(all_data)

# Shuffle the dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("✓ Dataset generated successfully")
print(f"  Total samples: {len(df)}")
print(f"  Real news: {len(df[df['label']==0])}")
print(f"  Fake news: {len(df[df['label']==1])}")

# Prepare features and target
X = df['text']
y = df['label']

print(f"\n✓ Splitting data into train and test sets...")
# Split the data (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Training samples: {len(X_train)}")
print(f"  Testing samples: {len(X_test)}")

# Create TF-IDF vectorizer
print(f"\n✓ Creating TF-IDF vectorizer...")
tfidf_vectorizer = TfidfVectorizer(
    stop_words='english',
    max_df=0.7,
    max_features=5000
)

# Fit and transform training data
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print(f"  Vocabulary size: {len(tfidf_vectorizer.vocabulary_)}")

# Train Passive Aggressive Classifier
print(f"\n✓ Training Passive Aggressive Classifier...")
model = PassiveAggressiveClassifier(
    max_iter=50,
    random_state=42,
    C=0.5
)

model.fit(X_train_tfidf, y_train)

# Make predictions
y_train_pred = model.predict(X_train_tfidf)
y_test_pred = model.predict(X_test_tfidf)

# Calculate accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\n{'='*60}")
print("MODEL TRAINING COMPLETE!")
print(f"{'='*60}")
print(f"Training Accuracy: {train_accuracy*100:.2f}%")
print(f"Testing Accuracy: {test_accuracy*100:.2f}%")

# Confusion matrix
cm = confusion_matrix(y_test, y_test_pred)
print(f"\nConfusion Matrix:")
print(f"  True Negatives (Real as Real): {cm[0][0]}")
print(f"  False Positives (Real as Fake): {cm[0][1]}")
print(f"  False Negatives (Fake as Real): {cm[1][0]}")
print(f"  True Positives (Fake as Fake): {cm[1][1]}")

# Classification report
print(f"\n{'='*60}")
print("CLASSIFICATION REPORT:")
print(f"{'='*60}")
print(classification_report(y_test, y_test_pred, 
                          target_names=['Real News', 'Fake News']))

# Save model and vectorizer
print(f"\n✓ Saving model files...")

with open('fake_news_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)

print(f"✓ Files saved successfully!")
print(f"  - fake_news_model.pkl")
print(f"  - tfidf_vectorizer.pkl")

# Feature importance (top words for fake vs real)
print(f"\n{'='*60}")
print("TOP INDICATORS:")
print(f"{'='*60}")

# Get feature names
feature_names = np.array(tfidf_vectorizer.get_feature_names_out())

# Get coefficients
coef = model.coef_[0]

# Top fake news indicators (positive coefficients)
top_fake_indices = coef.argsort()[-10:][::-1]
print("\nTop 10 Fake News Indicators:")
for i, idx in enumerate(top_fake_indices, 1):
    print(f"  {i}. '{feature_names[idx]}' (score: {coef[idx]:.4f})")

# Top real news indicators (negative coefficients)
top_real_indices = coef.argsort()[:10]
print("\nTop 10 Real News Indicators:")
for i, idx in enumerate(top_real_indices, 1):
    print(f"  {i}. '{feature_names[idx]}' (score: {coef[idx]:.4f})")

print(f"\n{'='*60}")
print("✅ MODEL READY TO USE!")
print(f"{'='*60}")
print("\nNext steps:")
print("  1. Run: python app.py")
print("  2. Open: http://127.0.0.1:5000/")
print(f"{'='*60}\n")