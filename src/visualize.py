import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib
import os

os.makedirs('../plots', exist_ok=True)

# загружаем данные
X_test = pd.read_csv('../data/X_test.csv')
y_test = pd.read_csv('../data/y_test.csv').values.ravel()
label_encoder = joblib.load('../models/label_encoder.pkl')

# предсказания всех моделей
models = {
    'Logistic Regression': joblib.load('../models/lr_model.pkl'),
    'Linear SVM': joblib.load('../models/svm_linear_model.pkl'),
    'RBF SVM': joblib.load('../models/svm_rbf_model.pkl'),
    'Naive Bayes': joblib.load('../models/nb_model.pkl'),
    'XGBoost': joblib.load('../models/xgb_model.pkl')
}

predictions = {}
for name, model in models.items():
    predictions[name] = model.predict(X_test.values)

# 1. матрицы ошибок
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

for idx, (name, y_pred) in enumerate(predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    axes[idx].set_title(name)
    axes[idx].set_xlabel('predicted')
    axes[idx].set_ylabel('true')

axes[5].axis('off')
plt.tight_layout()
plt.savefig('../plots/confusion_matrices.png', dpi=300)
plt.close()

# 2. сравнение accuracy
accuracies = {}
for name, y_pred in predictions.items():
    accuracies[name] = np.mean(y_pred == y_test)

plt.figure(figsize=(10, 6))
plt.bar(accuracies.keys(), accuracies.values(), color='steelblue', edgecolor='black')
plt.axhline(y=0.9, color='red', linestyle='--', label='0.9 baseline')
plt.ylabel('accuracy')
plt.title('model comparison')
plt.ylim(0, 1)
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig('../plots/accuracy_comparison.png', dpi=300)
plt.close()

# 3. топ-фичи для логистической регрессии
lr_model = models['Logistic Regression']
feature_names = pd.read_csv('../data/X_train.csv').columns

fig, axes = plt.subplots(3, 2, figsize=(15, 18))
axes = axes.flatten()

for idx, class_name in enumerate(label_encoder.classes_):
    ax = axes[idx]
    coef = lr_model.coef_[idx]
    top_idx = np.argsort(np.abs(coef))[-10:]
    top_features = feature_names[top_idx]
    top_coef = coef[top_idx]

    colors = ['green' if c > 0 else 'red' for c in top_coef]
    ax.barh(top_features, top_coef, color=colors, edgecolor='black')
    ax.set_title(f'{class_name}')
    ax.set_xlabel('coefficient')
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)

axes[5].axis('off')
plt.tight_layout()
plt.savefig('../plots/top_features_lr.png', dpi=300)
plt.close()