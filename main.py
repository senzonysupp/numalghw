# Задача 1

import numpy as np

v = np.array([[1], [0], [0]]) # Единичный вектор v
H = np.eye(v.shape[0]) - 2 * v @ v.T # Матрица H(v)
rank_H = np.linalg.matrix_rank(H) # Ранг матрицы
orthogonal_check = np.allclose(H.T @ H, np.eye(v.shape[0])) # Проверяем ортогональность

print("Матрица H:\n", H)
print("Ранг матрицы H:", rank_H)
print("Матрица H ортогональна:", orthogonal_check)


# Задача 2

def check_inequalities():
    n = 4
    m = 3
    # Вектор x для первого неравенства
    x = np.array([2, 2, 2, 2])
    norm_x_inf = np.linalg.norm(x, np.inf)
    norm_x_2 = np.linalg.norm(x, 2)
    lhs1 = norm_x_2
    rhs1 = np.sqrt(n) * norm_x_inf
    # Матрица A для последующих неравенств
    A = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0],
                  [0, 0, 1, 0]])
    norm_A_inf = np.linalg.norm(A, np.inf)
    norm_A_2 = np.linalg.norm(A, 2)
    norm_A_F = np.linalg.norm(A, 'fro')
    lhs2 = norm_A_inf
    rhs2 = np.sqrt(n) * norm_A_2
    lhs3 = norm_A_2
    mid3 = norm_A_F
    rhs3 = np.sqrt(min(m, n)) * norm_A_2
    lhs4 = norm_A_F
    rhs4 = np.sqrt(np.linalg.matrix_rank(A)) * norm_A_2
    print(f'1) ||x||2 = {lhs1:.3f} <= sqrt(n)*||x||inf = {rhs1:.3f}')
    print(f'2) ||A||inf = {lhs2:.3f} <= sqrt(n)*||A||2 = {rhs2:.3f}')
    print(f'3) ||A||2 = {lhs3:.3f} <= ||A||F = {mid3:.3f} <= sqrt(min(m,n))*||A||2 = {rhs3:.3f}')
    print(f'4) ||A||F = {lhs4:.3f} <= sqrt(rank(A))*||A||2 = {rhs4:.3f}')
check_inequalities()

# Задача 3

def inverse_rank_one_perturbation(u, v):
    vt_u = np.dot(v.T, u)
    scalar = 1 + vt_u
    if np.isclose(scalar, 0):
        raise ValueError("Матрица сингулярна, обратной не существует")
    alpha = -1 / scalar
    m = u.shape[0]
    I = np.eye(m)
    A_inv = I + alpha * np.outer(u, v)
    return A_inv, alpha
# Пример
u = np.array([1, 2, 3])
v = np.array([4, 5, 6])
A_inv, alpha = inverse_rank_one_perturbation(u, v)
print("Значение alpha:", alpha)
print("Обратная матрица A_inv:\n", A_inv)
# Проверка: A * A_inv ≈ I
A = np.eye(len(u)) + np.outer(u, v)
print("Проверка A * A_inv:\n", np.dot(A, A_inv))

# Задача 4

def check_frobenius_unitary(A, U):
    UA_F = np.linalg.norm(U @ A, 'fro')
    AU_F = np.linalg.norm(A @ U, 'fro')
    A_F = np.linalg.norm(A, 'fro')
    return UA_F, AU_F, A_F
# Пример
A = np.array([[1, 2], [3, 4]])
U = np.array([[0, 1], [1, 0]])  # унитарная (ортогональная) матрица
UA_F, AU_F, A_F = check_frobenius_unitary(A, U)
print(f"||UA||_F = {UA_F}")
print(f"||AU||_F = {AU_F}")
print(f"||A||_F = {A_F}")



# Задача 5

import time

# Параметры
N = 10000
D = 2
K = 5
# Случайные данные
np.random.seed(0)
data = np.random.rand(N, D)
centers = data[np.random.choice(N, K, replace=False)]
# Наивная реализация dist_ij с циклами
def dist_ij(data, centers):
    distances = np.zeros((data.shape[0], centers.shape[0]))
    for i, point in enumerate(data):
        for j, center in enumerate(centers):
            distances[i, j] = np.linalg.norm(point - center)
    return distances
# Векторизованная реализация dist_ij
def dist_ij_vectorized(data, centers):
    diff = data[:, np.newaxis, :] - centers[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=2)
    return dist
# Измерение времени наивной реализации
start = time.time()
distances_naive = dist_ij(data, centers)
print("Время наивной реализации:", time.time() - start, "секунд")
# Измерение времени векторизированной реализации
start = time.time()
distances_vec = dist_ij_vectorized(data, centers)
print("Время векторизованной реализации:", time.time() - start, "секунд")
# Проверка равенства результатов
print("Максимальное отклонение:", np.max(np.abs(distances_naive - distances_vec)))



# Задача 6

from numba import jit

# i) Предвыделение и цикл
def hofstadter_prealloc(n):
    a = np.zeros(n+1, dtype=np.int64)
    a[1], a[2] = 1, 1
    for i in range(3, n+1):
        a[i] = a[a[i-1]] + a[i - a[i-1]]
    return a
# ii) Списки Python и преобразование
def hofstadter_list(n):
    a = [0, 1, 1]
    for i in range(3, n+1):
        a.append(a[a[i-1]] + a[i - a[i-1]])
    return np.array(a)
# iii) JIT-компиляция
@jit(nopython=True)
def hofstadter_jit(n):
    a = np.zeros(n+1, dtype=np.int64)
    a[1], a[2] = 1, 1
    for i in range(3, n+1):
        a[i] = a[a[i-1]] + a[i - a[i-1]]
    return a
# Пример замера времени для n = 10^5
N = 10**5
start = time.time()
_ = hofstadter_prealloc(N)
print("Предвыделение массива + цикл:", time.time() - start, "секунд")
start = time.time()
_ = hofstadter_list(N)
print("Списки Python:", time.time() - start, "секунд")
start = time.time()
_ = hofstadter_jit(N)
print("JIT-компиляция:", time.time() - start, "секунд")

# Вычисление для a(10^8) более оптимальным методом
N_large = 10**8
start = time.time()
result_large = hofstadter_list(N_large)
print(f"a({N_large}) =", result_large[N_large])
print("Время вычисления для n=10^8 списками Python:", time.time() - start, "секунд")



# Задача 7

def fast_convolution(a, b):
    n = len(a) + len(b) - 1
    size = 1 << (n-1).bit_length()  # ближайшая степень двойки >= n
    A = np.fft.fft(a, size)
    B = np.fft.fft(b, size)
    C = A * B
    c = np.fft.ifft(C).real  # обратное преобразование
    return np.round(c[:n]).astype(int)
# Пример использования
a = [1, 2, 3]
b = [4, 5, 6]
c = fast_convolution(a, b)
print("Свертка:", c)

