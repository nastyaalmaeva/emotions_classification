import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

os.makedirs('../models', exist_ok=True)

df = pd.read_csv('../data/emotions.csv')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    # нижний регистр
    text = text.lower()

    # удаляем пунктуацию и цифры
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # токенизация
    words = text.split()

    # удаляем стоп-слова и лемматизируем
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return ' '.join(words)


df['clean_text'] = df['text'].apply(clean_text)

df.to_csv('../data/emotions_clean.csv', index=False)

print(f'saved {len(df)} texts to data/emotions_clean.csv')
print('\nbefore cleaning:')
print(df['text'].iloc[0])
print('\nafter cleaning:')
print(df['clean_text'].iloc[0])
print('\nclass distribution:')
print(df['label'].value_counts())