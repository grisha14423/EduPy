"""
Наиболее распространенные способы настройки языковых моделей — тонкая
настройка по инструкциям (instruction fine-tuning) и тонкая настройка по классификации (classification fine-tuning).
Тонкая (или точная) настройка по инструкциям предполагает обучение модели на наборе задач с помощью конкретных инструкций,
предназначенное для улучшения ее способности понимать и выполнять задачи, описанные в подсказках (или промтах, prompts),
введенных на естественном языке.

Мы можем рассматривать модель с тонкой настройкой по классификации как узкоспециализированную, и, как правило,
такую модель разработать проще, чем универсальную.

Тонкая настройка по инструкциям улучшает способность модели понимать и генерировать ответы на основе конкретных инструкций пользователя.
Такую настройку лучше всего использовать для моделей, которым необходимо выполнять различные задачи на основе сложных пользовательских инструкций,
поскольку она позволяет повысить гибкость и качество взаимодействия.

Настройка же по классификации идеально подходит для проектов, требующих точной категоризации данных на заранее заданные классы,
например для анализа тональности или обнаружения спама.
"""

import time
import matplotlib.pyplot as plt

# from pathlib import Path
import pandas as pd

# import utils
import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken
import llm_classes


# Скачивание и распаковка датасета SMS Spam Collection
# url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
# zip_path = "sms_spam_collection.zip"
# extracted_path = "sms_spam_collection"
# data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"
# utils.download_and_unzip_spam_data(url, zip_path, extracted_path, data_file_path)


# Загружаем датасет в DataFrame и выводим его на экран
# extracted_path = "sms_spam_collection"
# data_file_path = Path(extracted_path) / "SMSSpamCollection.tsv"
# df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])
# df
# print(df)

# print("\n" + str(df["Label"].value_counts()))

# print(df.head())
# print(df.shape)
# print(df.info())
# print(df["Label"].value_counts())
# print(df.isnull().sum())
# print(df.duplicated().sum())
# print(df["Text"].apply(len).describe())

"""
Несбалансированные данные
ham 4825
spam 747
"""


# Создание сбалансированного набора данных от датасета сообщений
def create_balanced_dataset(df):
    num_spam = df[df["Label"] == "spam"].shape[
        0
    ]  # Подсчитывает количество примеров с меткой spam
    ham_subset = df[
        df["Label"] == "ham"
    ].sample(
        num_spam, random_state=123
    )  # Случайно выбирает примеры с меткой ham, чтобы их количество соответствовало количеству примеров с меткой spam
    balanced_df = pd.concat(
        [ham_subset, df[df["Label"] == "spam"]]
    )  # Объединяет оба подмножества примеров в одно
    return balanced_df


# balanced_df = create_balanced_dataset(df)
# print(balanced_df["Label"].value_counts())

# balanced_df["Label"] = balanced_df["Label"].map(
#     {"ham": 0, "spam": 1}
# )  # преобразуем строковые метки "ham" и "spam" в целые числа 0 и 1 соответственно

# Разделение набора данных данных натри части: 70 % для обучения, 10 % для проверки и 20 % для тестирования
# train_df, validation_df, test_df = utils.random_split(balanced_df, 0.7, 0.1)

# Сохраним набор данных в виде файлов CSV, чтобы использовать его позже
# train_df.to_csv("train.csv", index=None)
# validation_df.to_csv("validation.csv", index=None)
# test_df.to_csv("test.csv", index=None)


# Далее нужно уровнять длину текстов сообщений, чтобы они были одинаковой длины.
# Это необходимо для того, чтобы модель могла обрабатывать их в пакетах (batch) одинакового размера.
# Сначала проверим код токена окончания текста

tokenizer = tiktoken.get_encoding("gpt2")
# print(tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"}))


# Настройка класса PyTorch Dataset (определяет,
# как загружаются и обрабатываются данные) для классификации на спам и не спам
class SpamDataset(Dataset):
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        self.data = pd.read_csv(csv_file)
        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]  # Предварительно токенизирует тексты

        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length  # Усекает последовательности, если они длиннее, чем max_length
            self.encoded_texts = [
                encoded_text[: self.max_length] for encoded_text in self.encoded_texts
            ]

        self.encoded_texts = [  # Дополняет последовательности до требуемой максимальной длины
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]

    def __getitem__(self, index):
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )

    def __len__(self):
        return len(self.data)

    def _longest_encoded_length(self):
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)

            if encoded_length > max_length:
                max_length = encoded_length

        return max_length


train_dataset = SpamDataset(csv_file="train.csv", max_length=None, tokenizer=tokenizer)

val_dataset = SpamDataset(
    csv_file="validation.csv", max_length=train_dataset.max_length, tokenizer=tokenizer
)

test_dataset = SpamDataset(
    csv_file="test.csv", max_length=train_dataset.max_length, tokenizer=tokenizer
)

# Создание загрузчиков данных PyTorch
num_workers = 0  # Эта установка обеспечивает совместимость с большинством компьютеров
batch_size = 8
torch.manual_seed(123)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=num_workers,
    drop_last=True,
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

test_loader = DataLoader(
    dataset=test_dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    drop_last=False,
)

# for input_batch, target_batch in train_loader:
#     pass
# print("Input batch dimensions:", input_batch.shape)
# print("Label batch dimensions", target_batch.shape)
# print("---------------------------------------------------------")
# print(f"{len(train_loader)} training batches")
# print(f"{len(val_loader)} validation batches")
# print(f"{len(test_loader)} test batches")


# Инициализация модели предобученной
CHOOSE_MODEL = "gpt2-small (124M)"
INPUT_PROMPT = "Every effort moves"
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
gpt.load_state_dict(torch.load("gpt2-small-124M.pth", weights_only=True))
gpt.eval()

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# gpt.to(device)

# print(gpt)

# Замораживание весов модели, чтобы предотвратить их обновление во время обучения
for param in gpt.parameters():
    param.requires_grad = False

# Заменяем выходной слой с 768 на 2, чтобы соответствовать количеству классов в задаче классификации (ham и spam)
torch.manual_seed(123)
num_classes = 2
gpt.out_head = torch.nn.Linear(
    in_features=BASE_CONFIG["emb_dim"], out_features=num_classes
)


# Делаем последний блок LayerNorm и последний блок трансформера обучаемыми
for param in gpt.trf_blocks[-1].parameters():
    param.requires_grad = True
for param in gpt.final_norm.parameters():
    param.requires_grad = True

inputs = tokenizer.encode("Do you have time")
inputs = torch.tensor(inputs).unsqueeze(0)
# print("Inputs:", inputs)
# print("Inputs dimensions:", inputs.shape)

with torch.no_grad():
    outputs = gpt(inputs)
# print("Outputs:\n", outputs)
# print("Outputs dimensions:", outputs.shape)

# Последний выходной токен (для классификации спама нужна только последняя позиция - имеет показатели внимания обо всех токена до него)
# print("Last output token:", outputs[:, -1, :])

# Можем получить метку класса:
# probas = torch.softmax(outputs[:, -1, :], dim=-1)
# label = torch.argmax(probas)
# print("Class label:", label.item())

# ИЛИ упростить, т.к. softmax тут не нужен
logits = outputs[:, -1, :]
label = torch.argmax(logits)
print("Class label simple:", label.item())


# Вычисление точности классификации
def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    model.eval()
    correct_predictions, num_examples = 0, 0

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)
            with torch.no_grad():
                logits = model(input_batch)[
                    :, -1, :
                ]  # Логиты последнего выходного токена
                predicted_labels = torch.argmax(logits, dim=-1)
                num_examples += predicted_labels.shape[0]
                correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / num_examples


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpt.to(device)
torch.manual_seed(123)
train_accuracy = calc_accuracy_loader(train_loader, gpt, device, num_batches=10)
val_accuracy = calc_accuracy_loader(val_loader, gpt, device, num_batches=10)
test_accuracy = calc_accuracy_loader(test_loader, gpt, device, num_batches=10)
print(f"Training accuracy: {train_accuracy * 100:.2f}%")
print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")
# Видим, что модель определяет случайно, нужно дообучить


# Сначала нужно определить функцию потерь для задачи классификации, которая будет использоваться для обучения модели.
# В данном случае мы будем использовать кросс-энтропийную функцию потерь (CrossEntropyLoss),
# которая является стандартной функцией потерь для задач классификации.
def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)[:, -1, :]  # логиты последнего выходного токена
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    return loss


# Вычисление потерь при классификации
def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


with torch.no_grad():
    train_loss = calc_loss_loader(train_loader, gpt, device, num_batches=5)
    val_loss = calc_loss_loader(val_loader, gpt, device, num_batches=5)
    test_loss = calc_loss_loader(test_loader, gpt, device, num_batches=5)
print(f"Training loss: {train_loss:.3f}")
print(f"Validation loss: {val_loss:.3f}")
print(f"Test loss: {test_loss:.3f}")


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


# Тонкая настройка модели для классификации спама
def train_classifier_simple(
    model, train_loader, val_loader, optimizer, device, num_epochs, eval_freq, eval_iter
):

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):  # Основной обучающий цикл
        model.train()  # Устанавливает модель в режим обучения

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # Обнуляет градиенты потерь
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()  # Вычисляет градиенты потерь
            optimizer.step()  # Обновляет веса модели, используя градиенты потерь
            examples_seen += input_batch.shape[0]  # Отслеживает примеры вместо токенов
            global_step += 1  # Необязательный шаг оценки

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Ep {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

    train_accuracy = calc_accuracy_loader(  # Вычисляет точность после каждой эпохи
        train_loader, model, device, num_batches=eval_iter
    )

    val_accuracy = calc_accuracy_loader(
        val_loader, model, device, num_batches=eval_iter
    )

    print(f"Training accuracy: {train_accuracy * 100:.2f}% | ", end="")
    print(f"Validation accuracy: {val_accuracy * 100:.2f}%")

    train_accs.append(train_accuracy)
    val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


# инициализируем оптимизатор, задаем количество эпох обучения
# и запускаем обучение
start_time = time.time()

torch.manual_seed(123)
optimizer = torch.optim.AdamW(gpt.parameters(), lr=5e-5, weight_decay=0.1)
num_epochs = 5

train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
    gpt,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs=num_epochs,
    eval_freq=50,
    eval_iter=5,
)

end_time = time.time()
execution_time_minutes = (end_time - start_time) / 60
print(f"Training completed in {execution_time_minutes:.2f} minutes.")


# используем Matplotlib, чтобы создать график функции потерь для
# обучающей и проверочной выборок
def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss"):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()
    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")
    fig.tight_layout()
    plt.savefig(f"{label}-plot.pdf")
    plt.show()


# epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
# examples_seen_tensor = torch.linspace(0, examples_seen, len(train_losses))
# plot_values(epochs_tensor, examples_seen_tensor, train_losses, val_losses)


# График точности классификации
# epochs_tensor = torch.linspace(0, num_epochs, len(train_accs))
# examples_seen_tensor = torch.linspace(0, examples_seen, len(train_accs))
# plot_values(epochs_tensor, examples_seen_tensor, train_accs, val_accs, label="точность")


# Показатели производительности
train_accuracy = calc_accuracy_loader(train_loader, gpt, device)
val_accuracy = calc_accuracy_loader(val_loader, gpt, device)
test_accuracy = calc_accuracy_loader(test_loader, gpt, device)
print(f"Training accuracy: {train_accuracy * 100:.2f}%")
print(f"Validation accuracy: {val_accuracy * 100:.2f}%")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")


# ТЕСТИРОВАНИЕ модели

# Использование модели для классификации новых текстов
# выполняет этапы предварительной обработки данных,
# аналогичные тем, которые мы использовали в SpamDataset
def classify_review(
    text, model, tokenizer, device, max_length=None, pad_token_id=50256
):

    model.eval()
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[1]
    input_ids = input_ids[: min(max_length, supported_context_length)]
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    predicted_label = torch.argmax(logits, dim=-1).item()
    return "spam" if predicted_label == 1 else "not spam"


text_1 = (
 "You are a winner you have been specially"
 " selected to receive $1000 cash or a $2000 award."
)
print(classify_review(
 text_1, gpt, tokenizer, device, max_length=train_dataset.max_length
))

text_2 = (
 "Hey, just wanted to check if we're still on"
 " for dinner tonight? Let me know!"
)
print(classify_review(
 text_2, gpt, tokenizer, device, max_length=train_dataset.max_length
 ))

torch.save(gpt.state_dict(), "review_classifier.pth")