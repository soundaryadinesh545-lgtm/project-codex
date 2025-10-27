import pandas as pd
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK resources (run this once)
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')

# --- Dummy Dataset Creation (Since I can't access your file or UCI directly) ---
# In a real scenario, you'd load a CSV/text file with 'message' and 'label' columns.
data = {
    'message': [
        "Go until jurong point, crazy.. Available only in bugis n great world la e buffet...",
        "Ok lar... Joking wif u oni...",
        "Free entry to a contest to win a new iPhone! Text 'WIN' to 888. T&C apply.",
        "U have a new message. Call 09061743810 now for a chance to win £1000 cash.",
        "Hey, just checking in about the meeting tomorrow.",
        "XXX-TICKETS: You are a winner! Click this link to claim your prize."
    ],
    'label': ['ham', 'ham', 'spam', 'spam', 'ham', 'spam']
}
df = pd.DataFrame(data)
df['label'] = df['label'].map({'ham': 0, 'spam': 1}) # Convert labels to numeric

# --- Preprocessing Function ---
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove punctuation/numbers
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

df['processed_message'] = df['message'].apply(preprocess_text)

# 1. Load and split
X = df['processed_message']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2. Convert text into numeric features (TF-IDF)
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 3. Train a simple model (Naive Bayes)
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# 4. Measure performance
y_pred = model.predict(X_test_vec)

print("--- Spam Mail Detector Results ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision (Spam): {precision_score(y_test, y_pred):.4f}")
print(f"F1 Score (Spam): {f1_score(y_test, y_pred):.4f}\n")
print("Confusion Matrix (0=Ham, 1=Spam):")
print(confusion_matrix(y_test, y_pred))