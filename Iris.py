import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler 
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import seaborn as sns
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

df = pd.read_csv("archive/Iris.csv")

print(df.head())

#info
print(df.info())

#summary 
print(df.describe())
#shape
print(df.shape)

#empty
print(df.isnull().sum())

#train test
features = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm','PetalWidthCm']
X = df[features]
y = df['Species']
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size = 0.2, random_state = 42 )

#knn
model = KNeighborsClassifier(n_neighbors = 3)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

#evaluation

class_report = classification_report(y_test, y_pred)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test,y_pred, average= 'weighted')

recall = recall_score(y_test, y_pred, average= 'weighted')

conf_matrix = confusion_matrix(y_test, y_pred)

print(f"""classification report:{class_report}
      \n accuracy:{accuracy}
      \n precision:{precision}
      \n recall:{recall}
      confusion matrix :{conf_matrix}""")

#heatmap
plt.figure(figsize= (6,4))
sns.heatmap(conf_matrix, annot= True, fmt = 'd', cmap = 'Blues',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('CONFUSION MATRIX')
plt.show()







