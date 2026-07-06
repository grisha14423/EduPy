import utils
import torch
import tiktoken
from functools import partial
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import time
from tqdm import tqdm
import re
import json

import llm_classes
import utils

# Загрузка данных
file_path = "instruction-data.json"
url = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
    "/main/ch07/01_main-chapter-code/instruction-data.json"
)
data = utils.download_and_load_file(file_path, url)
# print("Number of entries:", len(data))


# Реализация функции форматирования подсказок в стиле Alpaca
def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


# model_input = format_input(data[50])
# desired_response = f"\n\n### Response:\n{data[50]['output']}"
# print(model_input + desired_response)


# Разделение набора данных на обучающую, валидационную и тест выборки
train_portion = int(len(data) * 0.85)
test_portion = int(len(data) * 0.1)
val_portion = len(data) - train_portion - test_portion

train_data = data[:train_portion]
test_data = data[train_portion : train_portion + test_portion]
val_data = data[train_portion + test_portion :]

# print("Training set length:", len(train_data))
# print("Validation set length:", len(val_data))
# print("Test set length:", len(test_data))


# Реализация класса набора инструкций
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []

        for entry in data:
            instruction_plus_input = format_input(entry)
            response_text = f"\n\n### Response:\n{entry['output']}"
            full_text = instruction_plus_input + response_text
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


tokenizer = tiktoken.get_encoding("gpt2")


#  Процесс дополнения токеном конца текста для выравнивания последовательностей
def custom_collate_draft_1(batch, pad_token_id=50256, device="cpu"):
    batch_max_length = max(
        len(item) + 1 for item in batch
    )  # Находит самую длинную последовательность в пакете

    inputs_lst = []

    for item in batch:  # Дополняет и подготавливает входные данные
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])  # Удаляет токен, добавленный ранее
        inputs_lst.append(inputs)

    inputs_tensor = torch.stack(inputs_lst).to(
        device
    )  # Преобразует список входных данных в тензор и посылает его на целевое устройство
    return inputs_tensor


inputs_1 = [0, 1, 2, 3, 4]
inputs_2 = [5, 6]
inputs_3 = [7, 8, 9]
batch = (inputs_1, inputs_2, inputs_3)
# print(custom_collate_draft_1(batch))


# Обновленная функция collate генерирует целевые идентификаторы
# токенов из входных идентификаторов токенов
def custom_collate_draft_2(batch, pad_token_id=50256, device="cpu"):
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])  # Отсекает последний токен для входов
        targets = torch.tensor(padded[1:])  # Смещение +1 вправо для целей
        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


# Обновленная функция collate с добавлением игнорирования токенов паддинга в целевых идентификаторах токенов
def custom_collate_fn(
    batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, device="cpu"
):
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []
    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])
        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()

        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]
        inputs_lst.append(inputs)
        targets_lst.append(targets)

    inputs_tensor = torch.stack(inputs_lst).to(device)
    targets_tensor = torch.stack(targets_lst).to(device)
    return inputs_tensor, targets_tensor


# torch.nn.functional.cross_entropy игнорирует значение -100 и не учитывает при вычислениях


# Тесты с функцией потерь
# logits_1 = torch.tensor(
#  [[-1.0, 1.0],
#  [-0.5, 1.5]]
# )
# targets_1 = torch.tensor([0, 1]) # Правильные индексы токенов для генерации
# loss_1 = torch.nn.functional.cross_entropy(logits_1, targets_1)
# print(loss_1)

# logits_2 = torch.tensor(
#  [[-1.0, 1.0],
#  [-0.5, 1.5],
#  [-0.5, 1.5]]
# )
# targets_2 = torch.tensor([0, 1, 1])
# loss_2 = torch.nn.functional.cross_entropy(logits_2, targets_2)
# print(loss_2)

# targets_3 = torch.tensor([0, 1, -100])
# loss_3 = torch.nn.functional.cross_entropy(logits_2, targets_3)
# print(loss_3)
# print("loss_1 == loss_3:", loss_1 == loss_3)


# Создание загрузчика данных
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Создаем новую версию функции с предварительно заполненным аргументом устройства
customized_collate_fn = partial(
    custom_collate_fn, device=device, allowed_max_length=1024
)

# Инициализация загрузчиков данных
num_workers = 0
batch_size = 8
torch.manual_seed(123)

train_dataset = InstructionDataset(train_data, tokenizer)
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=True,
    drop_last=True,
    num_workers=num_workers,
)

val_dataset = InstructionDataset(val_data, tokenizer)
val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers,
)

test_dataset = InstructionDataset(test_data, tokenizer)
test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    collate_fn=customized_collate_fn,
    shuffle=False,
    drop_last=False,
    num_workers=num_workers,
)

# Инициализация модели и загрузка весов
CHOOSE_MODEL = "gpt2-medium (355M)"
BASE_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "drop_rate": 0.0,
    "qkv_bias": True,
}
model_configs = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
BASE_CONFIG.update(model_configs[CHOOSE_MODEL])


gpt = llm_classes.GPTModel(BASE_CONFIG)
gpt.load_state_dict(torch.load("gpt2-medium-355M.pth", weights_only=True))
gpt.eval()

input_text = """
Below is an instruction that describes a task. Write a response that
appropriately completes the request.
### Instruction:
Convert the active sentence to passive: 'The chef cooks the meal every day.'
"""

# token_ids = llm_classes.generate(
#     model=gpt,
#     idx=llm_classes.text_to_token_ids(input_text, tokenizer),
#     max_new_tokens=35,
#     context_size=BASE_CONFIG["context_length"],
#     eos_id=50256,
# )
# generated_text = llm_classes.token_ids_to_text(token_ids, tokenizer)
# response_text = generated_text[len(input_text) :].strip()
# print(response_text)


gpt.to(device)

print("🚀 ~ device:", device)

torch.manual_seed(123)
with torch.no_grad():
    train_loss = llm_classes.calc_loss_loader(train_loader, gpt, device, num_batches=5)
    val_loss = llm_classes.calc_loss_loader(val_loader, gpt, device, num_batches=5)
print("Training loss:", train_loss)
print("Validation loss:", val_loss)

# Обучение модели
start_time = time.time()
torch.manual_seed(123)
optimizer = torch.optim.AdamW(gpt.parameters(), lr=0.00005, weight_decay=0.1)
num_epochs = 2
train_losses, val_losses, tokens_seen = llm_classes.train_model_simple(
    gpt,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs=num_epochs,
    eval_freq=5,
    eval_iter=5,
    start_context=format_input(val_data[0]),
    tokenizer=tokenizer,
)
end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print(f"Training completed in {execution_time_minutes:.2f} minutes.")

# Графики потерь обучения и валидации
# epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
# utils.plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)

torch.manual_seed(123)
for entry in test_data[:3]:
    input_text = format_input(entry)
    token_ids = llm_classes.generate(
        model=gpt,
        idx=llm_classes.text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=256,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256,
    )
    generated_text = llm_classes.token_ids_to_text(token_ids, tokenizer)
    response_text = (
        generated_text[len(input_text) :].replace("### Response:", "").strip()
    )
    print(input_text)
    print(f"\nCorrect response:\n>> {entry['output']}")
    print(f"\nModel response:\n>> {response_text.strip()}")
print("-------------------------------------")

# Сохранение ответов модели в словарь
for i, entry in tqdm(enumerate(test_data), total=len(test_data)):
    input_text = format_input(entry)
    token_ids = llm_classes.generate(
        model=gpt,
        idx=llm_classes.text_to_token_ids(input_text, tokenizer).to(device),
        max_new_tokens=256,
        context_size=BASE_CONFIG["context_length"],
        eos_id=50256,
    )
    generated_text = llm_classes.token_ids_to_text(token_ids, tokenizer)
    response_text = (
        generated_text[len(input_text) :].replace("### Response:", "").strip()
    )
    test_data[i]["model_response"] = response_text
with open("instruction-data-with-response.json", "w") as file:
    json.dump(test_data, file, indent=4)


# Сохранение весов модели
file_name = f"{re.sub(r'[ ()]', '', CHOOSE_MODEL) }-sft.pth"
torch.save(gpt.state_dict(), file_name)
print(f"Model saved as {file_name}")