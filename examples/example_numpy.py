import numpy as np

n = 700
a = np.random.rand(n, n).astype(np.float32)
b = np.random.rand(n, n).astype(np.float32)

c = a @ b
print(float(c[0, 0]))

