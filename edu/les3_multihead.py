import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()

        # Проверка: d_out должно делиться на num_heads
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  #A

        # Инициализируем линейные проекции
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

        # Выходная проекция для объединения head'ов
        self.out_proj = nn.Linear(d_out, d_out)  #B

        self.dropout = nn.Dropout(dropout)

        # Регистрируем causal mask
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        # Проецируем в Q, K, V
        keys = self.W_key(x)   #C
        queries = self.W_query(x) #C
        values = self.W_value(x)  #C

        # Разделяем на головы через reshape
        # Добавляем измерение num_heads и разделяем последнее измерение
        # (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)   #D
        values = values.view(b, num_tokens, self.num_heads, self.head_dim) #D
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)#D

        # Транспонируем для правильного умножения
        # (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)   #E
        queries = queries.transpose(1, 2) #E
        values = values.transpose(1, 2)   #E

        # Вычисляем attention scores для каждой головы
        # (b, num_heads, num_tokens, head_dim) @ (b, num_heads, head_dim, num_tokens)
        # -> (b, num_heads, num_tokens, num_tokens)
        attn_scores = queries @ keys.transpose(2, 3)  #F

        # Маскируем future tokens
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]  #G

        # Применяем mask: заменяем 1 на -inf
        attn_scores.masked_fill_(mask_bool, -torch.inf)  #H

        # Нормализуем через softmax с масштабированием
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5,
            dim=-1
        )

        # Применяем dropout
        attn_weights = self.dropout(attn_weights)

        # Вычисляем context vectors для каждой головы
        # (b, num_heads, num_tokens, num_tokens) @ (b, num_heads, num_tokens, head_dim)
        # -> (b, num_heads, num_tokens, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)  #I

        # Объединяем головы: (b, num_tokens, num_heads, head_dim) -> (b, num_tokens, d_out)
        context_vec = context_vec.contiguous().view(
            b, num_tokens, self.d_out
        )  #J

        # Финальная проекция
        context_vec = self.out_proj(context_vec)  #K

        return context_vec

# КОММЕНТАРИИ ИЗ КНИГИ:
# - self.head_dim = d_out // num_heads определяет размерность каждой головы
# - out_proj объединяет информацию от всех голов
# - transpose(1, 2) необходим для эффективного batch matrix multiplication
# - .contiguous() гарантирует, что тензор лежит в памяти непрерывно перед view()

# Параметры для GPT-2 small
# torch.manual_seed(123)
# batch_size = 2
# num_tokens = 6
# d_in = 768   # Размерность эмбеддингов в GPT-2
# d_out = 768  # Такая же размерность на выходе
# num_heads = 16  # Количество голов в GPT-2 small

# # Создаем тестовый батч
# batch = torch.rand(batch_size, num_tokens, d_in)
# print("Input shape:", batch.shape)  # torch.Size([2, 6, 768])

# # Инициализируем multi-head attention
# context_length = num_tokens

# mha = MultiHeadAttention(
#     d_in=d_in,
#     d_out=d_out,
#     context_length=context_length,
#     dropout=0.0,
#     num_heads=num_heads
# )

# # Проверяем работу
# output = mha(batch)
# print("Output shape:", output.shape)  # torch.Size([2, 6, 768])

# # Проверяем количество параметров
# total_params = sum(p.numel() for p in mha.parameters())
# print(f"Total parameters: {total_params:,}")


def visualize_multihead_attention(model, batch, head_idx=0):
    """Визуализация attention weights для конкретной головы"""
    model.eval()

    with torch.no_grad():
        b, num_tokens, d_in = batch.shape

        # Получаем Q, K, V
        keys = model.W_key(batch)
        queries = model.W_query(batch)
        values = model.W_value(batch)

        # Разделяем на головы
        keys = keys.view(b, num_tokens, model.num_heads, model.head_dim)
        queries = queries.view(b, num_tokens, model.num_heads, model.head_dim)
        values = values.view(b, num_tokens, model.num_heads, model.head_dim)

        # Транспонируем
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Вычисляем attention scores
        attn_scores = queries @ keys.transpose(2, 3)

        # Применяем mask
        mask_bool = model.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # Softmax
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5,
            dim=-1
        )

        # Берем первую голову (или любую другую)
        head_weights = attn_weights[0, head_idx].cpu().numpy()

    # Визуализируем
    plt.figure(figsize=(6, 5))
    sns.heatmap(head_weights,
                cmap='Blues',
                annot=True,
                fmt='.2f',
                cbar=False)
    plt.title(f'Attention Weights - Head {head_idx + 1}')
    plt.xlabel('Keys')
    plt.ylabel('Queries')
    plt.tight_layout()
    plt.show() 

# Создаем модель и тестируем
torch.manual_seed(123)

mha = MultiHeadAttention(
    d_in=768,
    d_out=768,
    context_length=6,
    dropout=0.0,
    num_heads=12
)

test_batch = torch.rand(1, 6, 768)

# Визуализируем attention weights для разных голов
for head_idx in range(mha.num_heads):
    visualize_multihead_attention(mha, test_batch, head_idx)
    print(f"--- Head {head_idx + 1} ---\n")

# КОММЕНТАРИЙ:
# Разные головы показывают разные паттерны внимания!
# Некоторые фокусируются на соседних словах, другие — на дальних зависимостях



# 89163588070
# 89014086061