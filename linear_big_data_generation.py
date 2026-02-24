import numpy as np
import os

def gen_parameters() -> tuple[float, float, float, float, float]:
    left = np.random.randint(-10, 5)
    right = np.random.randint(5, 20)

    a = np.random.randint(-81, 81) / 10
    b = np.random.randint(-81, 81) / 10

    std = np.random.random()

    return left, right, a, b, std

def gen_linear_data(interval: tuple[int, int], a: float, b: float, noise: float, size: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(interval[0], interval[1], size)
    white_noise = np.random.normal(loc=0, scale=noise, size=size)
    y = a * x + b + white_noise

    return x, y

def write_meta(left: float, right: float, a: float, b: float, std: float, i: int) -> None:
    with open(f"meta.dat", 'a') as file:
        file.write(f"{i}: ({left}, {right}), y = {a:.4f} * x + {b:.4f}, std = {std:.4f}\n")

def write_to_csv(x: np.ndarray, y: np.ndarray, i: int) -> None:
    # Створюємо папку bigdata якщо немає
    os.makedirs("bigdata", exist_ok=True)
    with open(f"bigdata/{i}.csv", 'w') as file:
        for xi, yi in zip(x, y):
            file.write(f"{xi:.4f},{yi:.4f}\n")

if __name__ == "__main__":
    # Очищуємо meta.dat
    open("meta.dat", 'w').close()
    
    i = 1
    num_to_generate = 15

    while i <= num_to_generate:
        left, right, a, b, std = gen_parameters()
        x, y = gen_linear_data((left, right), a, b, std, size=1000)
        write_meta(left, right, a, b, std, i)
        write_to_csv(x, y, i)
        print(f"Згенеровано датасет {i}/15 (1000 точок)")
        i += 1

    print("Готово! 15 датасетів по 1000 точок у bigdata/, параметри в meta.dat")

