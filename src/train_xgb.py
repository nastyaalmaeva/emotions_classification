import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

os.makedirs('../models', exist_ok=True)

X_train = pd.read_csv('../data/X_train.csv').values
X_test = pd.read_csv('../data/X_test.csv').values
y_train = pd.read_csv('../data/y_train.csv').values.ravel()
y_test = pd.read_csv('../data/y_test.csv').values.ravel()

model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    use_label_encoder=False,
    eval_metric='mlogloss'
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print('xgboost')
print(f'accuracy: {accuracy_score(y_test, y_pred):.4f}')
print('\nclassification report:')
print(classification_report(y_test, y_pred))
print('confusion matrix:')
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, '../models/xgb_model.pkl')