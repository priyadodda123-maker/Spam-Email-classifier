# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Step 2: Create dataset (sample)
data = {
    'label': ['ham', 'spam', 'ham', 'spam', 'ham', 'spam'],
    'message': [
        'Hello how are you',
        'Win money now!!!',
        'Let us meet tomorrow',
        'Claim your free prize',
        'Are you coming today',
        'Congratulations you won lottery'
    ]
}

df = pd.DataFrame(data)

# Step 3: Convert labels to numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Step 4: Split data
X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 5: TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 6: Train model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 7: Test model
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Step 8: Predict new message
def predict_spam(msg):
    msg_vec = vectorizer.transform([msg])
    result = model.predict(msg_vec)
    return "Spam" if result[0] == 1 else "Not Spam"

# Test examples
print(predict_spam("Win a free iPhone now"))
print(predict_spam("Hi, how are you?"))
     output:
      Accuracy: 0.0 
      Not Spam
      Not Spam
