import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


grades = np.array([40,70,85])

# Linear regression

x = np.array([2,5,8]).reshape(-1,1)
y = grades

model = LinearRegression()
model.fit(x,y)

next_week = np.array([6])
linear_pred = model.predict(next_week)
print(f"Lineral regression prediction next week: {linear_pred}")