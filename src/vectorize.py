import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os

os.makedirs('../models', exist_ok=True)

df = pd.read_csv('../data/emotions_clean.csv')

X = df['clean_text'].values
y = df['label'].values

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

vectorizer = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print(f'train shape: {X_train_vec.shape}')
print(f'test shape: {X_test_vec.shape}')
print(f'classes: {label_encoder.classes_}')

# сохраняем как DataFrame (плотный, но удобный)
X_train_df = pd.DataFrame(X_train_vec.toarray(), columns=vectorizer.get_feature_names_out())
X_test_df = pd.DataFrame(X_test_vec.toarray(), columns=vectorizer.get_feature_names_out())

X_train_df.to_csv('../data/X_train.csv', index=False)
X_test_df.to_csv('../data/X_test.csv', index=False)

pd.DataFrame({'label': y_train}).to_csv('../data/y_train.csv', index=False)
pd.DataFrame({'label': y_test}).to_csv('../data/y_test.csv', index=False)

joblib.dump(vectorizer, '../models/vectorizer.pkl')
joblib.dump(label_encoder, '../models/label_encoder.pkl')