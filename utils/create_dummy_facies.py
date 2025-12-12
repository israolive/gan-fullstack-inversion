import numpy as np


np.save("dummy_facies.npy", np.random.randint(0, 2, (64, 64)))

print("Created dummy_facies.npy")
