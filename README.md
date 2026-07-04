# Emotions Classification

Классификация эмоций в текстах на пять классов: joy, sadness, anger, fear, surprise.

## Данные

7000 текстов, сгенерированных по шаблонам с эмоциональной окраской. Тексты содержат характерные для каждого класса слова, общую лексику и небольшой уровень шума (пересекающиеся эмоции).

## Методы

Сравнение пяти классификаторов:

- Логистическая регрессия
- Линейный SVM
- RBF SVM
- Наивный Байес
- XGBoost

## Предобработка

- Приведение к нижнему регистру
- Удаление пунктуации
- Удаление стоп-слов
- Лемматизация (WordNetLemmatizer)

## Векторизация

TF-IDF с ограничением словаря (3000 признаков) и биграммами.

## Результаты

| Метод | Accuracy |
|-------|----------|
| Logistic Regression | 0.981 |
| Linear SVM | 0.984 |
| RBF SVM | 0.979 |
| Naive Bayes | 0.960 |
| XGBoost | 0.982 |

## Запуск

```bash
pip install -r requirements.txt

python src/generate_data.py
python src/eda.py
python src/preprocess.py
python src/vectorize.py

python src/train_lr.py
python src/train_svm_linear.py
python src/train_svm_rbf.py
python src/train_nb.py
python src/train_xgb.py

python src/visualize.py