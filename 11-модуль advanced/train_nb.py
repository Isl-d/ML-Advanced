import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, f1_score
import nltk
from nltk.corpus import stopwords
import re
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Kinopoisk_Sentiment_Analysis")

nltk.download('stopwords', quiet=True)
russian_stopwords = set(stopwords.words('russian'))


def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    return pd.DataFrame(data)


def preprocess_text(text):
    text = text.lower()
    # Удаляем пунктуацию и цифры, оставляем только слова
    text = re.sub(r'[^а-яа-ёa-z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in russian_stopwords]
    return ' '.join(words)


# Загрузка
df = load_jsonl('kinopoisk.jsonl')

# Если датасет ОЧЕНЬ большой, можно взять случайную выборку для локального теста,
# расскомментировав строчку ниже (например, взять 20 000 строк):
# df = df.sample(n=20000, random_state=42)

df['processed_content'] = df['content'].apply(preprocess_text)

X_train, X_test, y_train, y_test = train_test_split(
    df['processed_content'], df['grade3'], test_size=0.2, random_state=42
)

mlflow.sklearn.autolog()

with mlflow.start_run(run_name="Naive_Bayes_Baseline"):
    # КРИТИЧЕСКИ ВАЖНО: ограничиваем словарь до 10 000 самых частых слов,
    # чтобы не переполнять оперативную память
    vectorizer = CountVectorizer(max_features=10000)

    X_train_bow = vectorizer.fit_transform(X_train)
    X_test_bow = vectorizer.transform(X_test)

    mlflow.log_param("vectorizer_type", "CountVectorizer")
    mlflow.log_param("max_features", 10000)

    clf = MultinomialNB()
    clf.fit(X_train_bow, y_train)

    y_pred = clf.predict(X_test_bow)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_macro", f1)

    print("--- Naive Bayes Baseline ---")
    print(classification_report(y_test, y_pred))