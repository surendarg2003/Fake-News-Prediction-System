import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

fake = pd.read_csv("/Users/surendar/Downloads/Fake-News-Prediction-System/Fake.csv")
true = pd.read_csv("/Users/surendar/Downloads/Fake-News-Prediction-System/True.csv")
fake['label'] = 0
true['label'] = 1
df = pd.concat([fake, true], axis=0)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.head()

plt.figure()
sns.countplot(x='label', data=df)
plt.title("Class Distribution")
plt.xticks([0,1], ['Fake', 'Real'])
plt.show()

df['text_length'] = df['text'].apply(len)
plt.figure()
sns.histplot(df[df['label']==0]['text_length'], bins=50, kde=True)
plt.title("Fake News Text Length Distribution")
plt.show()
plt.figure()
sns.histplot(df[df['label']==1]['text_length'], bins=50, kde=True)
plt.title("Real News Text Length Distribution")
plt.show()

df["text"] = df["text"].str.replace("reuters", "", case=False)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text
df['text'] = df['text'].apply(clean_text)

import nltk

nltk.download('punkt_tab')
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_nltk(text):

    text = text.lower()
    tokens = word_tokenize(text)

    tokens = [w for w in tokens if w.isalpha()]
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]

    return " ".join(tokens)

df["text"] = df["text"].apply(preprocess_nltk)

X = df['text']
y = df['label']

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42)

X_dev, X_test, y_dev, y_test = train_test_split(
    X_temp, y_temp, test_size=1/3, stratify=y_temp, random_state=42)
print(f"train:{len(X_train)},dev:{len(X_dev)},test:{len(X_test)}")
plt.bar(["train","dev","test"],[len(X_train),len(X_dev),len(X_test)])
plt.show()

vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_dev_tfidf = vectorizer.transform(X_dev)
X_test_tfidf = vectorizer.transform(X_test)

feature_names = vectorizer.get_feature_names_out()
tfidf_sum = X_train_tfidf.sum(axis=0)
tfidf_scores = np.array(tfidf_sum).flatten()
top_indices = tfidf_scores.argsort()[-20:]
top_words = feature_names[top_indices]
top_scores = tfidf_scores[top_indices]

plt.figure()
plt.barh(top_words, top_scores)
plt.title("Top 20 Important TF-IDF Words")
plt.show()

lr = LogisticRegression(max_iter=1000)
param_lr = {'C': [0.01, 0.1, 1, 10]}
grid_lr = GridSearchCV(lr, param_lr, cv=5)
grid_lr.fit(X_train_tfidf, y_train)
best_lr = grid_lr.best_estimator_
print(best_lr)

lr_dev_pred = best_lr.predict(X_dev_tfidf)
lr_dev_acc = accuracy_score(y_dev, lr_dev_pred)

print("Logistic Regression Dev Accuracy:", lr_dev_acc)

nb = MultinomialNB()

param_nb = {'alpha': [0.1, 0.5, 1.0, 2.0]}

grid_nb = GridSearchCV(nb, param_nb, cv=5)
grid_nb.fit(X_train_tfidf, y_train)

best_nb = grid_nb.best_estimator_
print(best_nb)

nb_dev_pred = best_nb.predict(X_dev_tfidf)
nb_dev_acc = accuracy_score(y_dev, nb_dev_pred)

print("Naive Bayes Dev Accuracy:", nb_dev_acc)

plt.figure()
plt.bar(['Logistic Regression', 'Naive Bayes'],
        [lr_dev_acc, nb_dev_acc])
plt.title("Model Comparison (Dev Accuracy)")
plt.ylim(0.8,1)
plt.show()

final_model = best_lr if lr_dev_acc > nb_dev_acc else best_nb

test_pred = final_model.predict(X_test_tfidf)
test_acc = accuracy_score(y_test, test_pred)

print("Final Test Accuracy:", test_acc)
print(classification_report(y_test, test_pred))

cm = confusion_matrix(y_test, test_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

def predict_news(news):
    news = clean_text(news)
    vector = vectorizer.transform([news])
    prediction = final_model.predict(vector)

    if prediction[0] == 1:
        return "REAL "
    else:
        return "FAKE "

predict_news(' New York governor questions the constitutionality of federal tax overhaul')

print(predict_news(' New York governor questions the constitutionality of federal tax overhaul'))