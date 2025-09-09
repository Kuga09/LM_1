# Цель: определить, положительный отзыв или отрицательный

from sklearn.feature_extraction.text import TfidfVectorizer   # преобразует текст в признаки с весами
from sklearn.linear_model import LogisticRegression           # модель: логистическая регрессия
from sklearn.model_selection import train_test_split          # делим данные
from sklearn.metrics import accuracy_score, confusion_matrix  # метрики качества

# Небольшой набор отзывов
texts = [
    "Мне очень понравилось, рекомендую",                # positive
    "Отвратительное обслуживание, не приду снова",      # negative
    "Еда вкусная, обслуживание хорошее",                # positive
    "Долго ждать, еда холодная",                        # negative
    "Прекрасный вечер, всем советую",                   # positive
    "Очень плохо, нерекомендую",                        # negative
]

# Метки (1 = положительный, 0 = отрицательный)
y = [1, 0, 1, 0, 1, 0]

# Создаём векторизатор (TF-IDF: учитывает частоту слов)
vec = TfidfVectorizer()

# Превращаем тексты в числовые признаки
X = vec.fit_transform(texts)

# Делим на train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=0)

# Создаём модель логистической регрессии
model = LogisticRegression()

# Обучаем модель
model.fit(X_train, y_train)

# Предсказания
pred = model.predict(X_test)

# Считаем точность и матрицу ошибок
print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

# Проверим новые отзывы
for s in ["Отлично, было здорово", "Плохой сервис, не советую"]:
    p = model.predict(vec.transform([s]))[0]
    print(s, "->", "POS" if p==1 else "NEG")
