import numpy as np
import matplotlib.pyplot as plt

metadata = np.load("pre_data/metadata.npy", allow_pickle=True).item()

print("Metadata keys:", metadata.keys())
print("Metadata 'keys':", metadata["keys"])
print("Metadata 't1_out':", metadata["t1_out"])
print("Metadata 't2_out':", metadata["t2_out"])
print("Metadata 'normalization':", metadata["normalization"])   
