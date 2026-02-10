import numpy as np


def act(x):  # активационная функция
    return 0 if x < 0.5 else 1


def go(v1, v2, v3):
    x = np.array([v1, v2, v3])  # вектор входных данных
    w11 = [0.3, 0.3, 0]  # веса нейронов
    w12 = [0.4, -0.5, 1]
    weight1 = np.array([w11, w12])  # скрытый слой из двух нейронов
    weight2 = np.array([-1, 1])  # выходной слой

    sum_hidden = weight1 @ x  # сумма по нейронам скрытого слоя
    print(sum_hidden)

    out_hidden = np.array([act(x) for x in sum_hidden])  # выход нейронов скрытого слоя
    print(out_hidden)

    sum_end = weight2 @ out_hidden  # сумма по нейронам выходного слоя
    y = act(sum_end)  # выход нейронов выходного слоя
    return y


# входные данные
v1 = 1
v2 = 0
v3 = 1

res = go(v1, v2, v3)
if res == 1:
    print("нравится")
else:
    print("не нравится")
