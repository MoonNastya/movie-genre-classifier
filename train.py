import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, f1_score

os.makedirs('models', exist_ok=True)

# ==============================================================================
# 1. ПОДГОТОВКА ДАННЫХ
# ==============================================================================
data_path = 'data/Movies_Genre_Description.csv'
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Файл {data_path} не найден! Скачайте его с Kaggle и положите в папку data/.")

df = pd.read_csv(data_path)

# Приводим названия столбцов к нижнему регистру и очищаем пропуски
df.columns = [c.lower() for c in df.columns]
df = df.dropna(subset=['description', 'genre'])
df['genre'] = df['genre'].str.strip().str.lower()

# Оставляем 6 основных жанров для сбалансированного обучения
target_genres = ['drama', 'comedy', 'horror', 'action', 'thriller', 'sci-fi']
df = df[df['genre'].isin(target_genres)]

# Берем до 2500 фильмов каждого жанра для высокой скорости и отсутствия перекоса классов
df = df.groupby('genre', group_keys=False).apply(lambda x: x.sample(min(len(x), 2500), random_state=42), include_groups=False).join(df[['genre']])

print(f"Всего отобрано фильмов для работы: {len(df)}")
print("Распределение по жанрам:\n", df['genre'].value_counts(), "\n")

# Признаки (X) — текстовое описание фильма (description)
# Правильный ответ (y) — жанр фильма (genre)
X = df['description'].astype(str)
y = df['genre']

# Кодируем текстовые названия жанров в числа с помощью словаря
genres_list = sorted(y.unique())
genre_to_id = {genre: idx for idx, genre in enumerate(genres_list)}
id_to_genre = {idx: genre for genre, idx in genre_to_id.items()}
y_num = y.map(genre_to_id)

# Разделяем данные: 80% для обучения и кросс-валидации, 20% в "сейф" для финальной проверки
X_train, X_test, y_train, y_test = train_test_split(
    X, y_num, test_size=0.20, random_state=42, stratify=y_num
)

# Преобразуем текст в числовую матрицу TF-IDF (нормализация весов слов заменяет масштабирование)
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==============================================================================
# 2. ОБУЧЕНИЕ И ДИАГНОСТИКА (СРАВНЕНИЕ ДВУХ ПОДХОДОВ)
# ==============================================================================
# Подход 1: Простое правило (собственная реализация по ключевым словам)
def keyword_baseline_predict(texts):
    predictions = []
    for text in texts:
        t = text.lower()
        if any(w in t for w in ['space', 'alien', 'planet', 'robot', 'future', 'sci-fi']):
            pred_genre = 'sci-fi'
        elif any(w in t for w in ['ghost', 'demon', 'zombie', 'killer', 'murder', 'horror', 'blood']):
            pred_genre = 'horror'
        elif any(w in t for w in ['funny', 'laugh', 'wedding', 'party', 'comedy', 'hilarious']):
            pred_genre = 'comedy'
        elif any(w in t for w in ['agent', 'terrorist', 'gun', 'police', 'soldier', 'war', 'battle']):
            pred_genre = 'action'
        elif any(w in t for w in ['secret', 'mystery', 'detective', 'kidnap', 'crime', 'investigat']):
            pred_genre = 'thriller'
        else:
            pred_genre = 'drama'
        predictions.append(genre_to_id.get(pred_genre, 0))
    return np.array(predictions)

# Подход 2: Сложный ML-алгоритм — Логистическая регрессия
ml_model = LogisticRegression(max_iter=1000, random_state=42)

# Стратифицированная кросс-валидация на 5 блоков
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(ml_model, X_train_tfidf, y_train, cv=skf, scoring='f1_macro')

print("=== РЕЗУЛЬТАТЫ КРОСС-ВАЛИДАЦИИ (5 ФОЛДОВ) ===")
print(f"Средний Macro F1 (Logistic Regression): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})\n")

# Обучаем модель на всей тренировочной выборке
ml_model.fit(X_train_tfidf, y_train)

# Проверяем оба подхода на тестовых данных
y_pred_rule = keyword_baseline_predict(X_test)
y_pred_ml = ml_model.predict(X_test_tfidf)

f1_rule = f1_score(y_test, y_pred_rule, average='macro')
f1_ml = f1_score(y_test, y_pred_ml, average='macro')

print("=== СРАВНЕНИЕ ПОДХОДОВ НА ТЕСТЕ ===")
print(f"1. Простое правило по ключевым словам (Macro F1): {f1_rule:.4f}")
print(f"2. Модель Logistic Regression (Macro F1):          {f1_ml:.4f}\n")

print("--- Подробный отчёт по ошибкам (Logistic Regression) ---")
print(classification_report(y_test, y_pred_ml, target_names=genres_list, zero_division=0))

# Визуализация главной ошибки (Матрица ошибок)
cm = confusion_matrix(y_test, y_pred_ml)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=genres_list)
disp.plot(cmap='Blues', xticks_rotation=45)
plt.title('Матрица ошибок классификации жанров (IMDb)')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png')
plt.show()

# ==============================================================================
# 3. ФИНАЛЬНЫЙ ОТБОР И СОХРАНЕНИЕ МОДЕЛИ
# ==============================================================================
cm_no_diag = cm.copy()
np.fill_diagonal(cm_no_diag, 0)
max_err_idx = np.unravel_index(np.argmax(cm_no_diag), cm_no_diag.shape)
confused_true = genres_list[max_err_idx[0]]
confused_pred = genres_list[max_err_idx[1]]

artifact = {
    'vectorizer': vectorizer,
    'model': ml_model,
    'id_to_genre': id_to_genre
}

model_file = 'models/genre_classifier.pkl'
with open(model_file, 'wb') as f:
    pickle.dump(artifact, f)

print("=======================================================")
print(f"Лучшая модель — Logistic Regression (TF-IDF). Её ключевая метрика на новых данных (Macro F1) — {f1_ml:.4f}.")
print(f"Чаще всего она путает жанры «{confused_true}» и «{confused_pred}».")
print(f"Модель успешно сохранена в файл: {model_file}")
print("=======================================================")
