import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("bank-full.csv")
data.columns = ("age","job","marital","education","default","balance","housing","loan","contact","day","month","duration","campaign","pdays","previous","poutcome","y")
print(data.head())
print(data.describe())
print(data.info())


from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
data["age"] = label_encoder.fit_transform(data["age"])
data["job"] = label_encoder.fit_transform(data["job"])
data["marital"] = label_encoder.fit_transform(data["marital"])
data["education"] = label_encoder.fit_transform(data["education"])
data["default"] = label_encoder.fit_transform(data["default"])
data["housing"] = label_encoder.fit_transform(data["housing"])
data["loan"] = label_encoder.fit_transform(data["loan"])
data["contact"] = label_encoder.fit_transform(data["contact"])
data["day"] = label_encoder.fit_transform(data["day"])
data["month"] = label_encoder.fit_transform(data["month"])
data["duration"] = label_encoder.fit_transform(data["duration"])
data["campaign"] = label_encoder.fit_transform(data["campaign"])
data["pdays"] = label_encoder.fit_transform(data["pdays"])
data["previous"] = label_encoder.fit_transform(data["previous"])
data["poutcome"] = label_encoder.fit_transform(data["poutcome"])
data["y"] = label_encoder.fit_transform(data["y"])

X = data["age","job","marital","education","default","balance","housing","loan","contact","day","month","duration","campaign","pdays","previous","poutcome","y"]
Y = data["y"]

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X,Y, test_size=.2, random_state=2)
from sklearn.tree import DecisionTreeClassifier
classifier = DecisionTreeClassifier(criterion='entropy', random_state=0)
classifier.fit(X_train, Y_train)

y_pred = classifier.predict(X_test)

from sklearn.metrics import classification_report, confusion_matrix
matrix = confusion_matrix(Y_test, y_pred)
sns.heatmap(matrix, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print(classification_report(Y_test, y_pred))