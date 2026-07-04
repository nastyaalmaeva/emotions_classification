import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

os.makedirs('../models', exist_ok=True)

X_train = pd.read_csv('../data/X_train.csv').values
X_test = pd.read_csv('../data/X_test.csv').values
y_train = pd.read_csv('../data/y_train.csv').values.ravel()
y_test = pd.read_csv('../data/y_test.csv').values.ravel()

model = MultinomialNB(alpha=1.0)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print('naive bayes')
print(f'accuracy: {accuracy_score(y_test, y_pred):.4f}')
print('\nclassification report:')
print(classification_report(y_test, y_pred))
print('confusion matrix:')
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, '../models/nb_model.pkl')