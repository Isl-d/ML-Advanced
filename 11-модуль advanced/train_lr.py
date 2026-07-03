import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score
import nltk
from nltk.corpus import stopwords
import re
import mlflow
import mlflow.sklearn

# Настройка подключения к MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Kinopoisk_Sentiment_Analysis")

# Загрузка стоп-слов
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
    # Оставляем только буквы и пробелы
    text = re.sub(r'[^а-яа-ёa-z\s]', '', text)
    words = text.split()
    words = [word for word in words if word not in russian_stopwords]
    return ' '.join(words)


# Загрузка данных
df = load_jsonl('kinopoisk.jsonl')

# Если скрипт всё ещё падает из-за нехватки памяти, раскомментируйте строчку ниже:
# df = df.sample(n=20000, random_state=42)

df['processed_content'] = df['content'].apply(preprocess_text)

X_train, X_test, y_train, y_test = train_test_split(
    df['processed_content'], df['grade3'], test_size=0.2, random_state=42
)

# Включаем автологирование для sklearn
mlflow.sklearn.autolog()

with mlflow.start_run(run_name="Logistic_Regression_TFIDF"):
    # Оптимизация памяти: max_features=10000 ограничивает размер словаря
    # ngram_range=(1, 2) позволяет модели учитывать словосочетания из двух слов
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000)

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Логируем параметры векторизатора
    mlflow.log_param("vectorizer_type", "TfidfVectorizer")
    mlflow.log_param("ngram_range", "1-2")
    mlflow.log_param("max_features", 10000)

    # Обучаем логистическую регрессию
    # Добавлен параметр n_jobs=-1, чтобы задействовать все ядра процессора для ускорения
    clf = LogisticRegression(max_iter=1000, C=1.0, n_jobs=-1)
    clf.fit(X_train_tfidf, y_train)

    # Предсказание
    y_pred = clf.predict(X_test_tfidf)

    # Расчет метрик
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='macro')

    # Логирование метрик
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_macro", f1)

    print("--- Logistic Regression + TF-IDF ---")
    print(classification_report(y_test, y_pred))