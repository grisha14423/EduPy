# Самовнимание — это механизм, который используется для вычисления более
# эффективных входных представлений. Он позволяет каждой позиции во входной последовательности взаимодействовать со всеми остальными позициями
# в той же последовательности и оценивать их вклад (важность) при вычислении
# представления последовательности.

# Часть «само» в названии механизма относится к его способности вычислять весовые
# коэффициенты внимания, связывая различные позиции в пределах одной входной
# последовательности. Он оценивает и  изучает взаимосвязи и  зависимости между
# различными частями входных данных

# Цель механизма самовнимания — вычислить контекстный вектор для каждого входного элемента, который объединяет информацию из всех остальных
# входных элементов.

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken

import random
import math


# Простая реализация sliding window для создания input-target пар для обучения модели с вниманием
# Предположим, у нас есть закодированный текст
enc_sample = [290, 4920, 2241, 287, 257, 3626, 6100]

# Параметры
context_size = 4  # Длина входной последовательности

# Создаем input-target пары
# print("Input-Target пары:")
# for i in range(1, context_size + 1):
#     context = enc_sample[:i]
#     desired = enc_sample[i]
#     print(f"{context} ----> {desired}")

# --------------------------------------------------------------------



class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        # Токенизируем весь текст
        token_ids = tokenizer.encode(txt)

        # Создаем chunks с помощью sliding window
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]

            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


# Комментарий из книги:
# - max_length: количество токенов в каждом примере
# - stride: шаг смещения окна (stride=1 для перекрытия, stride=max_length без перекрытия)
# - target_chunk сдвинут на 1 позицию вперед относительно input_chunk


def create_dataloader_v1(
    txt,
    batch_size=4,
    max_length=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0,
):
    """
    Создает DataLoader для обучения GPT

    Args:
        txt: исходный текст
        batch_size: количество примеров в батче
        max_length: длина последовательности
        stride: шаг sliding window
        shuffle: перемешивать ли данные
        drop_last: отбрасывать ли последний неполный батч
        num_workers: количество процессов для загрузки данных
    """
    tokenizer = tiktoken.get_encoding("gpt2")
    token_ids = tokenizer.encode(raw_text)

    print("Токенов:", len(token_ids))

    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)

    print("Samples:", len(dataset))

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )

    return dataloader


# Комментарий преподавателя:
# - num_workers=0 означает загрузку в основном процессе (хорошо для маленьких датасетов)
# - num_workers>0 запускает параллельную загрузку (ускоряет для больших датасетов)
# - drop_last=True предотвращает проблемы с очень маленькими последними батчами

# Загружаем текст
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# Создаем dataloader с маленькими параметрами для демонстрации
# dataloader = create_dataloader_v1(
#     raw_text,
#     batch_size=4,
#     max_length=4,
#     stride=2,  # Без перекрытия для простоты
#     shuffle=False
# )

# Итерируемся по батчам
# data_iter = iter(dataloader)
# inputs, targets = next(data_iter)
# inputs2, targets2 = next(data_iter)

# print("\nInputs shape:", inputs.shape)
# print("\nTargets shape:", targets.shape)
# print("\nFirst batch inputs:", inputs)
# print("\nFirst batch targets:", targets)
# print("\nSecond batch inputs:", inputs2)
# print("\nSecond batch targets:", targets2)

# print("\nNumber of batches in dataloader:", dataloader.__len__())  # Количество батчей в даталоадере


# -------------------------------------------------------------------- Свой dataloader
data = [
    [1, 2],
    [3, 4],
    [5, 6],
    [7, 8],
]

class MyDataset:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    
dataset = MyDataset(data)

# print("Длина датасета:", len(dataset))
# print("Первый элемент датасета:", dataset[0])
# print("Второй элемент датасета:", dataset[1])


class MyDataLoader:
    def __init__(
        self,
        dataset,
        batch_size,
        shuffle=False,
        drop_last=False,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __iter__(self):

        indices = list(range(len(self.dataset)))

        if self.shuffle:
            random.shuffle(indices)

        for start in range(
            0,
            len(indices),
            self.batch_size,
        ):
            batch_indices = indices[
                start : start + self.batch_size
            ]

            if (
                self.drop_last
                and len(batch_indices)
                < self.batch_size
            ):
                continue

            batch = [
                self.dataset[i]
                for i in batch_indices
            ]

            yield batch

    def __len__(self):

        if self.drop_last:
            return len(self.dataset) // self.batch_size

        return math.ceil(
            len(self.dataset) / self.batch_size
        )


dataset = MyDataset(data)

loader = MyDataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    drop_last=True
)

for batch in loader:
    print(f"Batch: {batch}")



# SOFTMAX - переводит логиты (сырые предсказания модели) в вероятности, которые суммируются до 1. Это будут веса внимания
# Это позволяет модели оценивать важность каждого элемента входной последовательности при вычислении контекстного вектора.
# Для каждого элемента:
# Возводим в экспоненту.
# Считаем сумму всех экспонент.
# Делим на эту сумму.
def softmax(x):
    x = x - x.max()

    # Для каждого элемента вектора x вычисляем экспоненту(e^x), что позволяет нам получить положительные значения, которые можно интерпретировать как вероятности. 
    # Вычитание максимального значения из x перед экспонентой помогает предотвратить переполнение чисел при вычислении экспоненты, что может произойти при больших значениях вектора x.
    exp_x = torch.exp(x)

    return exp_x / exp_x.sum()

    # torch.exp(x) / torch.exp(x).sum(dim=-1, keepdim=True) # Для бачей нужно указывать размерность (dim) для суммирования и сохранять размерность (keepdim=True) для корректного деления 

# когда мы вычислили нормализованные веса внимания, мы готовы
# к последнему шагу — вычислению контекстного вектора z(2) путем умножения
# вложенных входных токенов x(i) на соответствующие веса внимания, а затем
# суммирования полученных векторов 

