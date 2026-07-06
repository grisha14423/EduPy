# print("Hello World")
# print(22 / 5)
# print(22 // 5) # Деление без остатка
# print(22 % 5)

# x = input('Input:')

# print(x)
# print(type(x))

# print(int(x))
# print(type(int(x)))



# -------------------------------------------------
# Циклы и условия

# y = int(input('Input a number:'))

# x = input('Input something:')
# x = 0

# if x:
#     print('True')
# else:
#     print('False')

# while x < 2:
#     print(x)
#     x = x + 1

# for i in range(5): # Выведет 5 раз (от 0 до 4)
#     print(x)
#     x = x + 1

# for i in range(1,5): # Выведет 4 раза
# for i in range([10, 19, 22, 30]): # Отработает с этими числами в i



# ----------------------------------------------
# Для массивов
# print(list('hello')) # Сделает массив из строки
# arr = [1,2,3,4]
# len(arr)
# sum(arr)
# max(arr)
# min(arr)



# ------------------------------
# random
# import random
# print(random.random()) # Случайное число от 0 до 1
# print(random.randint(1, 10)) # Случайное число от 1 до 10






# --------------------------------------------
# Структуры данных
# a = [1,2,3,4,5]
# b = a.copy() # Создает копию массива
# print(b) # [1, 2, 3, 4, 5]
# a.clear() # Очищает массив, возвращает None
# print(a) # []
# print(b) # [1, 2, 3, 4, 5]


# d = dict(a=1, b=2, c=3) # Создает словарь
# print(d) # {'a': 1, 'b': 2, 'c': 3}
# print(d['a']) # 1

# d['d'] = 4 # Добавляет элемент в словарь

# -------------------------------------------------
# import collections
# d = collections.defaultdict(int) # Создает словарь, который возвращает 0 для несуществующих ключей
# d[1] = 'test' # Добавляет 1 в словарь, который возвращает 0 для несуществующих ключей
# print(d)

# for x in 'hello lol':
#     d[x] += 1 # Считает количество каждого символа в строке
# print(d) # defaultdict(<class 'int'>, {'h': 1, 'e ': 1, 'l': 3, 'o': 2, ' ': 1, 't': 1})




# -----------------------------
# Множества set (не допускают повторов)
# p = set() # Создает пустое множество
# p.add(1) # Добавляет элемент в множество
# p.add(2)
# p.add(2) # Не добавляет, так как множество не допускает повторов

# set работает гораздо быстрее, чем list при проверке наличия элемента, так как использует хеширование


# ------------------------------------
# Генраторы и итераторы 

# a = [3 * x for x in range(5)] # Создает массив из 5 элементов, каждый элемент - это 3 умноженное на индекс
# print(a) # [0, 3, 6, 9, 12]

# my_iter = iter(a) # Создает итератор из массива
# print(next(my_iter)) # 0
# print(next(my_iter)) # 3
# print(next(my_iter)) # 6

# Можно итерировать и строки, так как они являются итерируемыми объектами
# my_iter = iter('hello')
# print(next(my_iter)) # h
# print(next(my_iter)) # e


# -------------------------------------------
# lambda

# lambda x: x * 2 # Создает анонимную функцию, которая умножает входное значение на 2
# print((lambda x: x * 2)(5)) # 10






# ---------------------------------
# Работа с файлами

# f = open('test.txt', 'r') # Открывает файл для чтения
# g = open('output.txt', 'w') # Открывает файл для записи

# x = f.readline() # Читает одну строку из файла
# y = f.readline() # Читает одну строку из файла

# g.write(str(int(x) + int(y))) # Записывает строку в файл
# f.close() # Закрывает файл
# g.close() # Закрывает файл


# Но есть вариант с контекстным менеджером, который автоматически закрывает файл после работы с ним
# with open('test.txt', 'r') as f: # Открывает файл для чтения, автоматически закрывает его после работы
#     x = f.readline() # Читает одну строку из файла
#     y = f.readline() # Читает одну строку из файла

#     # Можно внутри открытия файла использовать его для записи, так как он уже открыт для чтения
#     with open('output.txt', 'w') as g: # Открывает файл для записи, автоматически закрывает его после работы
#         g.write(str(int(x) + int(y))) # Записывает строку в файл





# ---------------------------------------
# Модули
# import mod # Импортирует модуль mod.py, который находится в той же папке, что и main.py
# mod.test_mod() 

# from mod import test_mod 
# test_mod() 

# from mod import test_mod as tm # Можно импортировать функцию с другим именем, чтобы не конфликтовать с другими функциями с таким же именем
# tm()   




# -------------------------------
# Классы и объекты
class Person: # Создает класс Person
    def __init__(self, name, age): # Конструктор класса, который вызывается при создании объекта класса
        self.name = name # Создает атрибут name и присваивает ему значение name
        self.age = age


# Приватные атрибуты и методы
class Person:
    def __init__(self, name, age):
        self.__name = name # Создает приватный атрибут __name, который не может быть доступен извне класса (по соглашению)
        self.__age = age 

    def say_hello(self):
        print(f'Hello, my name is {self.__name} and I am {self.__age} years old.') # Выводит приветствие

    def get_name(self): # Создает метод get_name, который возвращает значение приватного атрибута __name
        return self.__name

    def get_age(self):
        return self.__age

    def set_name(self, name): # Создает метод set_name, который устанавливает значение приватного атрибута __name
        self.__name = name

    def set_age(self, age):
        self.__age = age

    # Можно также использовать декораторы @property и @setter для создания геттеров и сеттеров, чтобы не вызывать методы get_name() и set_name() при работе с атрибутами класса
    @property
    def name(self):
        return self.__name

    @name.setter
    def name(self, name):
        self.__name = name

    @property
    def age(self):
        return self.__age

    @age.setter
    def age(self, age):
        self.__age = age


# p = Person('Alice', 30) # Создает объект класса Person с именем Alice и возрастом 30
# p.say_hello() # Выводит приветствие



# class Student(Person): # Создает класс Student, который наследует класс Person
#     def __init__(self, name, age, grade): # Конструктор класса Student, который вызывает конструктор класса Person и добавляет атрибут grade
#         super().__init__(name, age) # Вызывает конструктор класса Person
#         self.grade = grade # Создает атрибут grade и присваивает ему значение grade

#     def say_hello(self): # Переопределяет метод say_hello класса Person
#         print(f'Hello, my name is {self.name}, I am {self.age} years old and I am in grade {self.grade}.') # Выводит приветствие с информацией о классе Student


# s = Student('Bob', 20, 12) # Создает объект класса Student с именем Bob, возрастом 20 и классом 12




# ---------------------------------------------------------------
# async/await
import asyncio

async def fetch(id):
    await asyncio.sleep(2)
    return id

async def main():
    print("Start fetching...")
    start = asyncio.get_running_loop().time()

    results = await asyncio.gather(
        fetch(0),
        fetch(1),
        fetch(2)
    )

    print(results)

    end = asyncio.get_running_loop().time()

    print(end - start)

# asyncio.run(main())



# Когда не нужно ждать сразу результата
async def worker():
    await asyncio.sleep(3)
    return "готово"

async def main():
    task = asyncio.create_task(worker())
    print("работаем")

    await asyncio.sleep(1)
    print("ещё работаем")

    result = await task
    print(result)

# asyncio.run(main())