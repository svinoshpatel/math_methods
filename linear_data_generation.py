import numpy as np

def gen_parameters() -> tuple[float, float, float, float, float]:
    left = np.random.randint(-10, 5)
    right = np.random.randint(5, 20)

    a = np.random.randint(-81, 81) / 10
    b = np.random.randint(-81, 81) / 10

    std = np.random.random()

    return left, right, a, b, std

def gen_linear_data(interval: tuple[int, int], a: float, b: float, noise: float, size: int = 50) -> tuple(list[float]):
    x = np.linspace(interval[0], interval[1], size)
    white_noise = np.random.normal(loc=0, scale=noise, size=50)
    y = a * x + b + white_noise

    return x, y

def write_meta(left: float, right: float, a: float, b: float, std: float, i: int) -> None:
    with open(f"meta.dat", 'a') as file:
        file.write(f"{i}: ({left}, {right}), y = {a:.4} * x + {b:.4}, std = {std}\n")

def write_to_csv(x: float, y: float, i: int) -> None:
    with open(f"data/{i}.csv", 'w') as file:
        for i, j in zip(x, y):
            file.write(f"{i:.4},{j:.4}\n")

if __name__=="__main__":
    i = 1
    num_to_generate = 15

    while i < num_to_generate:
        left, right, a, b, std = gen_parameters()
        x, y = gen_linear_data((left, right), a, b, std)
        write_meta(left, right, a, b, std, i)

        write_to_csv(x, y, i)

        i += 1
