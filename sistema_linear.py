import numpy as np

def gauss_seidel(A, b, x0=None, tol=1e-6, max_iter=100):
    n = len(b)

    # Chute inicial
    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float)

    for k in range(max_iter):
        x_ant = x.copy()

        for i in range(n):
            soma = 0

            for j in range(n):
                if j != i:
                    soma += A[i][j] * x[j]

            x[i] = (b[i] - soma) / A[i][i]

        # Erro máximo entre duas iterações
        erro = np.max(np.abs(x - x_ant))

        print(f"Iteração {k+1}: x = {x}, erro = {erro:.10f}")

        # Critério de parada
        if erro < tol:
            print("\nConvergiu!")
            return x

    print("\nNúmero máximo de iterações atingido.")
    return x


# ==========================================
# COLOQUE O SEU SISTEMA AQUI
# ==========================================

A = np.array([
    [3,   -0.1, -0.2],
    [0.1,  7,   -0.3],
    [0.3, -0.2, 10]
], dtype=float)

b = np.array([
    7.85,
    -19.3,
    71.4
], dtype=float)


# Chute inicial
x0 = [0, 0, 0]

# Executar Gauss-Seidel
resultado = gauss_seidel(A, b, x0)

print("\nSolução final:")
for i, valor in enumerate(resultado):
    print(f"x{i+1} = {valor:.6f}")
