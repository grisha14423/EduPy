import torch

# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader
import tiktoken
import math
from pathlib import Path
import llm_classes


torch.set_printoptions(
    sci_mode=False
)  # Отключает показ через экспоненту (полезно при просмотре mean и var)


# ---------------------------------------------------- Инициализация модели по конфигу и тесты по кол-ву параметров модели и размеру

# batch = []
# txt1 = "Every effort moves you"
# txt2 = "Every day holds a"
# batch.append(torch.tensor(tokenizer.encode(txt1)))
# batch.append(torch.tensor(tokenizer.encode(txt2)))
# batch = torch.stack(batch, dim=0)

# torch.manual_seed(123)
# model = GPTModel(GPT_CONFIG_124M)
# out = model(batch)
# print("Input batch:\n", batch)
# print("\nOutput shape:", out.shape)
# print(out)

# total_params = sum(p.numel() for p in model.parameters())
# print(f"\nTotal number of parameters: {total_params:,}")

# print("Token embedding layer shape:", model.tok_emb.weight.shape)
# print("\nOutput layer shape:", model.out_head.weight.shape)

# total_params_gpt2 = total_params - sum(p.numel() for p in model.out_head.parameters())
# print(f"\nNumber of trainable parameters considering weight tying: {total_params_gpt2:,}")

# print("\nParameters in the first transformer block:")
# block = model.trf_blocks[0]

# att_params = sum(
#     p.numel()
#     for p in block.att.parameters()
# )

# ff_params = sum(
#     p.numel()
#     for p in block.ff.parameters()
# )

# print(f"Attention params: {att_params:,}")
# print(f"FeedForward params: {ff_params:,}")

# for name, param in block.att.named_parameters():
#     print(
#         f"{name:20s} {param.numel():,}"
#     )

# print()

# for name, param in block.ff.named_parameters():
#     print(
#         f"{name:20s} {param.numel():,}"
#     )


# print('\nРасчет памяти:')
# total_size_bytes = total_params * 4
# total_size_mb = total_size_bytes / (1024 * 1024)
# print(f"Total size of the model: {total_size_mb:.2f} MB")


# ------------------------------------------ Проверка потерь на обучающей и валидационной выборках для скаченной модели
tokenizer = tiktoken.get_encoding("gpt2")

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.0,
    "qkv_bias": True,
}

current_dir = Path(__file__).parent
file_path = current_dir / "the-verdict.txt"

with open(file_path, "r", encoding="utf-8") as file:
    text_data = file.read()

total_characters = len(text_data)
total_tokens = len(tokenizer.encode(text_data))
print("Characters:", total_characters)
print("Tokens:", total_tokens)

train_ratio = 0.90
split_idx = int(train_ratio * len(text_data))
train_data = text_data[:split_idx]
val_data = text_data[split_idx:]

train_loader = llm_classes.create_dataloader_v1(
    train_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=True,
    shuffle=True,
    num_workers=0,
)

val_loader = llm_classes.create_dataloader_v1(
    val_data,
    batch_size=2,
    max_length=GPT_CONFIG_124M["context_length"],
    stride=GPT_CONFIG_124M["context_length"],
    drop_last=False,
    shuffle=False,
    num_workers=0,
)


model = llm_classes.GPTModel(GPT_CONFIG_124M)
model.load_state_dict(torch.load("gpt2-small-124M.pth", weights_only=True))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

with torch.no_grad():
    train_loss = llm_classes.calc_loss_loader(train_loader, model, device)
    val_loss = llm_classes.calc_loss_loader(val_loader, model, device)

print("Training loss:", train_loss)
print("Validation loss:", val_loss)
print("Train PPL:", math.exp(train_loss))
print("Val PPL:", math.exp(val_loss))


# ---------------------------------------------------------------------------------- Обучение модели, сохранение и загрузка весов
# model.to(device)
# optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
# num_epochs = 14
# train_losses, val_losses, tokens_seen = train_model_simple(
#     model,
#     train_loader,
#     val_loader,
#     optimizer,
#     device,
#     num_epochs=num_epochs,
#     eval_freq=5,
#     eval_iter=5,
#     start_context="Every effort moves you",
#     tokenizer=tokenizer,
# )

# Сохранение весов модели
# torch.save({
#  "model_state_dict": model.state_dict(),
#  "optimizer_state_dict": optimizer.state_dict(),
#  },
#  "model_and_optimizer.pth"
# )

# загрузка весов модели
# checkpoint = torch.load("model_and_optimizer.pth", map_location=device)
# model = GPTModel(GPT_CONFIG_124M)
# model.load_state_dict(checkpoint["model_state_dict"])
# model.to(device)
# optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
# optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
# model.train()
# Далее можно продолжить обучать модель


# ------------------------------------------------------------------------------ График потерь на выборках при обучении
# epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
# plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)


# -------------------------------------------------------------------------- Тестирование генерации текста
# torch.manual_seed(123)
# model = GPTModel(GPT_CONFIG_124M)

# start_context = "Hello, I am"
# encoded = tokenizer.encode(start_context)
# print("encoded:", encoded)
# encoded_tensor = torch.tensor(encoded).unsqueeze(0)
# print("encoded_tensor.shape:", encoded_tensor.shape)

# model.eval()  # Отключает отсев в режиме предсказания отключает случайные компоненты, такие как отсев, которые используются только во время обучения
# out = generate_text_simple(
#     model=model,
#     idx=encoded_tensor,
#     max_new_tokens=6,
#     context_size=GPT_CONFIG_124M["context_length"],
# )
# print("Output:", out)
# print("Output length:", len(out[0]))

# decoded_text = tokenizer.decode(out.squeeze(0).tolist()) # Преобразуем обратно в текст
# print(decoded_text)


# ------------------------------------------------------------------------------------- Загрузка модели и генерация текста
# GPT_CONFIG_124M = {
#     "vocab_size": 50257,
#     "context_length": 1024,
#     "emb_dim": 768,
#     "n_heads": 12,
#     "n_layers": 12,
#     "drop_rate": 0.0,
#     "qkv_bias": True,
# }

# gpt = GPTModel(GPT_CONFIG_124M)
# gpt.load_state_dict(torch.load("gpt2-small-124M.pth", weights_only=True))
# gpt.eval()

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# gpt.to(device)

# torch.manual_seed(123)


# tokenizer = tiktoken.get_encoding("gpt2")

# token_ids = generate(
#     model=gpt.to(device),
#     idx=text_to_token_ids("Every effort moves", tokenizer).to(device),
#     max_new_tokens=30,
#     context_size=GPT_CONFIG_124M["context_length"],
#     top_k=1,
#     temperature=1.0
# )

# print("Output text:\n", token_ids_to_text(token_ids, tokenizer))
