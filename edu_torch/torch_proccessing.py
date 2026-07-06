import torch

# Подготовка данных для обучения модели
data = torch.load('wine-red.pt')
print("Данные из файла wine-red.pt:\n", data)
print("\nРазмер данных:", data.shape)

index = torch.randperm(data.shape[0])
print("\nИндексы для перемешивания:", index)
data_shuffled = data[index]
print("\nПеремешанные данные:\n", data_shuffled)

x, y = data_shuffled[:, :-1], data_shuffled[:, -1:] # Разделяет признаки и целевую переменную (последний столбец - это целевая переменная, остальные - признаки), строки все
print("\nПризнаки (x):\n", x)
print("\nЦелевая переменная (y):\n", y)

x_train, y_train = x[:1000], y[:1000] # Берем первые 1000 строк для обучения
x_val, y_val = x[1000:], y[1000:] # Берем оставшиеся строки для валидации
print("\nДанные для обучения (x_train):\n", x_train.shape)
print("\nДанные для обучения (y_train):\n", y_train.shape)
print("\nДанные для валидации (x_val):\n", x_val.shape)
print("\nДанные для валидации (y_val):\n", y_val.shape)

# Нормализация данных
mean = x_train.mean(0)
std = x_train.std(0)
print("\nСреднее значение по столбцам (x_train):", mean)
print("\nСтандартное отклонение по столбцам (x_train):", std)

x_train_normalized = (x_train - mean) / std
x_val_normalized = (x_val - mean) / std
print("\nНормализованные данные для обучения (x_train_normalized):\n", x_train_normalized)
print("\nНормализованные данные для валидации (x_val_normalized):\n", x_val_normalized)

# print("\nОбратная нормализация для x_train:\n", (x_train_normalized * std) + mean)

torch.save(x_train_normalized, 'x_train.pt')
torch.save(x_val_normalized, 'x_val.pt')
torch.save(y_train, 'y_train.pt')
torch.save(y_val, 'y_val.pt')

# Можно сохранить еще и mean, std для обратной нормализации при предсказании на новых данных