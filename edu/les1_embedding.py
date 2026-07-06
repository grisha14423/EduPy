import re
import tiktoken
import torch
import torch.nn as nn
from collections import Counter

with open("voc.txt", "r", encoding="utf-8") as f:
  raw_text = f.read()

print("Всего символов в тексте:", len(raw_text))

# print(" первый символ из текста:", raw_text[:1]) # Берет первый символ из текста
# print(" первые 10 символов из текста:", raw_text[:10]) # Берет первые 10 символов из текста

preprocessed = re.split(r'([,.:;?_!"()\']\s|--|\s)', raw_text)
preprocessed = [item.strip() for item in preprocessed if item.strip()]

# print("Продвинутый токенизатор (10 эл.):", preprocessed[:9])

# Шаг 1: Получаем все уникальные токены и сортируем их

all_tokens = sorted(set(preprocessed))
vocab_size = len(all_tokens)

print(f"\nРазмер моего словаря (уникальные токены): {vocab_size}")
# print("10 эл. словаря:", all_tokens[:9]) # В моем словаре есть такие элементы: "Буря - не отсоединился символ

# Шаг 2: Создаем словарь: токен → ID
vocab = {token: integer for integer, token in enumerate(all_tokens)}

print("\Топ-5 моего словаря:")
for i, (token, idx) in enumerate(vocab.items()):
    print(f"{token}: {idx}")
    if i >= 5:  # Показываем только первые несколько
        break


# Средняя длина токена

avg_len_unique = sum(len(token) for token in all_tokens) / len(all_tokens)
print(f"\nСредняя длина уникального токена моего словаря: {avg_len_unique:.2f} символов") # С округлением до 2 знаков после запятой

# Подсчёт статистики по токенам
token_freq = Counter(preprocessed)

# Общая статистика
print(f"Всего моих токенов: {len(preprocessed)}")

# Топ-10 самых частых
print("\nТоп-10 самых частых моих токенов:")
for token, freq in token_freq.most_common(10):
    print(f"'{token}': {freq} раз(а)")

# Частота конкретного токена 
print(f"\nЧастота токена '\"Буря': {token_freq['\"Буря']}")


# Работа с tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
integers = tokenizer.encode(raw_text, allowed_special={""})

# 1) Размер vocabulary по моему тексту
unique_token_ids = sorted(set(integers))
vocab_size_text = len(unique_token_ids)
print("\nРазмер vocabulary по тексту tiktoken:", vocab_size_text)


# 2) Средняя длина токена по моему тексту
# Для каждого уникального token_id декодируем строку и считаем длину
token_texts = [tokenizer.decode([token_id]) for token_id in unique_token_ids]
avg_token_len_text = sum(len(t) for t in token_texts) / len(token_texts)
print(f"Средняя длина токена по тексту tiktoken: {avg_token_len_text:.2f} символов")

# 3) Частота каждого токена по моему тексту
token_freq = Counter(integers)

print("\nТоп-5 самых частых токенов tiktoken:")
for token_id, freq in token_freq.most_common(5):
    print(f"{token_id}: {repr(tokenizer.decode([token_id]))} -> {freq}")




# 2 Проверка токенизации неизвестного слова BPE
print("\nПроверка токенизации BPE слова 'высокопроизводительный':")

unknown_word = "высокопроизводительный пере_кур"

# Получаем token IDs для каждого символа/подстроки
tokens = []

for char in unknown_word:
    token_id = tokenizer.encode(char)
    tokens.extend(token_id)
    print(f"'{char}' -> {token_id}")

print(f"\nFull tokenization: {tokens}")


# Декодируем обратно
reconstructed = tokenizer.decode(tokens)
print(f"\nReconstructed: '{reconstructed}'")
print(f"Original:      '{unknown_word}'")


# 3 Работа с embeddings (полный pipeline подготовки input embeddings)

text_batch = [
    tokenizer.encode("высокопроизводительный пере_кур"),
    tokenizer.encode("ещё один пример")
]


max_seq_len = max(len(x) for x in text_batch)
padded = [x + [0] * (max_seq_len - len(x)) for x in text_batch]
input_ids = torch.tensor(padded, dtype=torch.long)

vocab_size = tokenizer.n_vocab
output_dim = 3
max_len = 128

torch.manual_seed(123)

token_embedding_layer = nn.Embedding(vocab_size, output_dim)
pos_embedding_layer = nn.Embedding(max_len, output_dim)

batch_size, seq_len = input_ids.shape

token_embeds = token_embedding_layer(input_ids)

position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch_size, seq_len)
position_embeds = pos_embedding_layer(position_ids)

input_embeds = token_embeds + position_embeds

print("input_ids shape:", input_ids.shape)
print("token_embeds shape:", token_embeds.shape)
print("position_ids shape:", position_ids.shape)
print("position_embeds shape:", position_embeds.shape)
print("input_embeds shape:", input_embeds.shape)

