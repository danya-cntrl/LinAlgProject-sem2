import numpy as np
import matplotlib.pyplot as plt
import sympy as sp


def format_not_int_number(x):
    if abs(x - round(x)) < 1e-10:
        return f"{int(round(x))}"
    return f"{x:.2f}"

def print_matr(mat, name=""):
    if name:
        print(f"{name}:")
    for row in mat:
        row_str = " ".join(format_not_int_number(v) for v in row)
        print(f" [{row_str}]")
    print()


def print_vec(vec, name, idx=None):
    if idx is not None:
        label = f"{name}{idx}"
    else:
        label = name
    formatted = " ".join(format_not_int_number(v) for v in vec)
    print(f"{label} = [{formatted}]")


def kernel(M):
    U, S, Vt = np.linalg.svd(M)
    return Vt[S <= 1e-10].T


def gs(vectors, normalize=True):
    vecs = [v.copy().astype(float) for v in vectors]
    basis = []
    for v in vecs:
        w = v.copy()
        for u in basis:
            w -= np.dot(v, u) / np.dot(u, u) * u
        if np.linalg.norm(w) > 1e-12:
            if normalize:
                w /= np.linalg.norm(w)
            basis.append(w)
    return basis


def matrix_exponential_analytic(A):
    t = sp.Symbol('t', real=True)
    A_sym = sp.Matrix(A)
    eigvals = A_sym.eigenvals()
    eigvects = A_sym.eigenvects()
    P_list = []
    for val, mult, vecs in eigvects:
        for vec in vecs:
            P_list.append(vec)
    P = sp.Matrix.hstack(*P_list)
    D = sp.diag(*[sp.exp(val * t) for val in eigvals.keys()])
    P_inv = P.inv()
    return P * D * P_inv


def print_sym_matrix(mat, name=""):
    if name:
        print(f"{name}:")
    for i in range(mat.rows):
        row = []
        for j in range(mat.cols):
            elem = mat[i, j]
            if elem == 0:
                row.append("0")
            else:
                elem_str = str(sp.simplify(elem))
                elem_str = elem_str.replace("1.0*", "").replace("1*", "")
                elem_str = elem_str.replace(".0", "")
                import re
                elem_str = re.sub(r'exp\(([^)]+)\)', r'e^(\1)', elem_str)
                elem_str = elem_str.replace("*", "")
                elem_str = elem_str.replace("-", " - ")
                elem_str = elem_str.replace("  ", " ")
                row.append(elem_str)
        print(f" [{ ' '.join(row)}]")
    print()


def draw_cube(A, eigvals, eigvecs):
    vertices = np.array([[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1],
                         [-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1]])
    transformed = vertices @ A.T
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    arrows = [eigvecs[:, i] / np.linalg.norm(eigvecs[:, i]) * 2.0 for i in range(3)]
    colors = ['red', 'green', 'blue']

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    for e in edges:
        ax.plot(vertices[e, 0], vertices[e, 1], vertices[e, 2], 'b-', linewidth=2,
                label='Исходный куб' if e == edges[0] else '')
        ax.plot(transformed[e, 0], transformed[e, 1], transformed[e, 2], 'orange', linewidth=2,
                label='A·куб' if e == edges[0] else '')
    for i, v in enumerate(arrows):
        ax.quiver(0, 0, 0, v[0], v[1], v[2], color=colors[i], linewidth=3,
                  arrow_length_ratio=0.2, label=f'λ={eigvals[i]:.2f}')
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Действие оператора на куб')
    ax.legend()
    plt.show()


def main():
    A = np.array([[2, 1, 0], [0, 3, 0], [0, 0, 4]], dtype=float)
    print_matr(A, "Матрица A")

    ker = kernel(A)
    print("1. Ядро оператора A (ker A):")
    if ker.size == 0 or ker.shape[1] == 0:
        print("Ядро тривиально: ker A = {0}")
    else:
        for i in range(ker.shape[1]):
            print_vec(ker[:, i], "k", idx=i+1)
    print()

    eigvals, eigvecs = np.linalg.eig(A)
    vec_list = [eigvecs[:, i] for i in range(3)]
    print("2. Исходные собственные векторы:")
    for i, v in enumerate(vec_list):
        print_vec(v, "v", idx=i+1)
    print()

    ortho_vecs = gs(vec_list)
    print("Ортонормированные векторы после Грама-Шмидта:")
    for i, u in enumerate(ortho_vecs):
        print_vec(u, "u", idx=i+1)
    print()

    coeffs = np.poly(A)
    print("3. Проверка теоремы Гамильтона-Кэли:")
    print(f"p(λ) = {coeffs[0]:.4f} λ^3 + {coeffs[1]:.4f} λ^2 + {coeffs[2]:.4f} λ + {coeffs[3]:.4f}")
    pA = np.zeros_like(A)
    for i, c in enumerate(coeffs):
        power = 3 - i
        if power == 0:
            pA += c * np.eye(3)
        else:
            pA += c * np.linalg.matrix_power(A, power)
    print_matr(pA, "p(A)")
    print(f"p(A) - нулевая матрица? {np.allclose(pA, np.zeros_like(pA))}\n")

    exp_At = matrix_exponential_analytic(A)
    print_sym_matrix(exp_At, "4. Экспонента оператора e^(At)")

    print("5. Дополнительные проверки:")
    print(f"Симметричность (A^T == A): {np.allclose(A, A.T)}")
    if not np.allclose(A, A.T):
        print("Матрица несимметрична: A[0,1]=1, A[1,0]=0")
    ATA = A.T @ A
    is_orth = np.allclose(ATA, np.eye(3))
    print(f"Ортогональность (A^T·A == I): {is_orth}")
    if not is_orth:
        print_matr(ATA, "A^T·A")

    draw_cube(A, eigvals, eigvecs)

if __name__ == "__main__":
    main()