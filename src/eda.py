import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import os

os.makedirs('../plots', exist_ok=True)

df = pd.read_csv('../data/emotions_clean.csv')

print('dataset shape:', df.shape)
print('\nclass distribution:')
print(df['label'].value_counts())

# длина текстов
df['text_length'] = df['clean_text'].str.split().str.len()

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
df['text_length'].hist(bins=30, edgecolor='black', alpha=0.7)
plt.title('text length distribution')
plt.xlabel('words')
plt.ylabel('count')

plt.subplot(1, 2, 2)
df.groupby('label')['text_length'].mean().sort_values().plot(kind='bar')
plt.title('average text length by class')
plt.xlabel('class')
plt.ylabel('average words')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('../plots/text_length.png', dpi=300)
plt.close()

# частотность слов
all_words = ' '.join(df['clean_text']).split()
word_freq = Counter(all_words).most_common(20)

plt.figure(figsize=(12, 6))
words, counts = zip(*word_freq)
plt.bar(words, counts, edgecolor='black', alpha=0.7)
plt.title('top 20 words')
plt.xlabel('word')
plt.ylabel('frequency')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('../plots/top_words.png', dpi=300)
plt.close()

# частотность слов по классам
fig, axes = plt.subplots(3, 2, figsize=(15, 18))
axes = axes.flatten()

for idx, label in enumerate(df['label'].unique()):
    ax = axes[idx]
    words = ' '.join(df[df['label'] == label]['clean_text']).split()
    word_freq = Counter(words).most_common(10)
    words, counts = zip(*word_freq)
    ax.bar(words, counts, edgecolor='black', alpha=0.7)
    ax.set_title(label)
    ax.set_xticklabels(words, rotation=45)

axes[5].axis('off')
plt.tight_layout()
plt.savefig('../plots/top_words_by_class.png', dpi=300)
plt.close()