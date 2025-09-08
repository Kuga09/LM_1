from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


text = [
    "Завтра собрание в 10:00", # work letter
    "Поехали на дачу в выходные", # personal letter
    "Отправьте отчет до вечера", # work letter
    "С днем рождения!", # personal letter
    "Не забудьте связаться с клиентом", # work letter
    "С годовщиной!", # personal letter
    "До 20 числа вам выплатят отпускные", # work letter
    "Привет! Когда пойдем в кафе?", # personal letter
]

lable = [1,0,1,0,1,0,1,0] # 1 - work, 0 - personal

text_train, text_test, y_train, y_test = train_test_split(text,lable,test_size=0.33,random_state=42)

pipe = make_pipeline(
    CountVectorizer(), 
    MultinomialNB()
)
pipe.fit(text_train,y_train)
y_pred = pipe.predict(text_test)

print(f"Accuracy: {accuracy_score(y_test,y_pred)}")

print("New:", pipe.predict(["Здравствуйте, завтра совещание в 12:00"])[0])
print("New:", pipe.predict(["Привет! Вечером свободен?"])[0])