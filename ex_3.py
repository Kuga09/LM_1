# Цель: определить вид цветка (3 варианта)

from sklearn.datasets import load_iris                # загружаем готовый датасет "Iris"
from sklearn.model_selection import train_test_split  # делим данные на train/test
from sklearn.tree import DecisionTreeClassifier       # модель: дерево решений
from sklearn.metrics import accuracy_score, classification_report  # метрики

# Загружаем данные (длина/ширина лепестков и чашелистиков)
data = load_iris()
X = data.data   # признаки (числовые характеристики цветков)
y = data.target # классы (0=setosa, 1=versicolor, 2=virginica)

# Делим данные
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

# Создаём дерево решений (глубина = 3)
clf = DecisionTreeClassifier(max_depth=3, random_state=1)

# Обучаем дерево
clf.fit(X_train, y_train)

# Делаем предсказания
pred = clf.predict(X_test)

# Считаем точность и выводим отчёт
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=data.target_names))

# Проверим на одном цветке
sample = [[5.0, 3.4, 1.5, 0.2]]  # параметры цветка
print("Predicted class:", data.target_names[clf.predict(sample)[0]])
