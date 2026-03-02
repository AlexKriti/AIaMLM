import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 1. Загрузка данных
print("Загрузка датасета Titanic (train.csv)...")
df = pd.read_csv("train.csv")

print("\nПервые 5 строк исходных данных:")
print(df.head())

# 2. Общая информация
print("\nИнформация о датасете:")
print(df.info())

print("\nТипы данных:")
print(df.dtypes)

# 3. Пропущенные значения ДО обработки
print("\nКоличество пропущенных значений ДО обработки:")
print(df.isnull().sum())

# 4. Заполнение пропущенных значений
# Числовые признаки — медиана (используем .median() для всего столбца)
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Fare"].fillna(df["Fare"].median(), inplace=True)

# Категориальные признаки — мода (самое частое значение)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Cabin содержит слишком много пропусков — удаляем столбец
df.drop("Cabin", axis=1, inplace=True)

print("\nКоличество пропущенных значений ПОСЛЕ обработки:")
print(df.isnull().sum())

# 5. Нормализация числовых данных (MinMaxScaler)
scaler = MinMaxScaler()
numeric_cols = ["Age", "Fare", "SibSp", "Parch"]
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("\nПервые строки после нормализации (Age, Fare, SibSp, Parch теперь в [0,1]):")
print(df[numeric_cols].head())

# 6. Кодирование категориальных признаков
# Удаляем ненужные текстовые столбцы
df.drop(["Name", "Ticket"], axis=1, inplace=True)

# One-Hot Encoding с drop_first=True (избегаем ловушки фиктивных переменных)
df = pd.get_dummies(df, columns=["Sex", "Embarked", "Pclass"], drop_first=True)

print("\nПервые строки после кодирования категорий:")
print(df.head())

print("\nРазмер датасета после обработки:", df.shape)

# 7. Сохранение обработанных данных
df.to_csv("processed_titanic.csv", index=False)
print("\nОбработанный датасет сохранён как 'processed_titanic.csv'")
print("Работа завершена успешно.")