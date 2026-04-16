import numpy as np
from model import model
from plotter import plotting_model
from beta_funcs import *
import random

seed = 67
random.seed(seed)
np.random.seed(seed)

arms = 10
num_steps = 100
num_runs = 1000
beta_counts = 10
# starters = [-3, -2, -1, 0, 1, 2, 3]
# betas = np.logspace(0,3, beta_counts)
# betas = np.array([1, 10, 100, 1000])
# print(betas)
# betas = [10, 100, 1000]
beta_func_params = []

# temperatures = b
# temperatures = [1e-4, 1e-3, 1e-2, 1e-1]
temperatures = [1e-3]
# run over many temperature values
# for start in starters:
for temperature in temperatures:
    # betas = np.logspace(start, start+3, beta_counts)
    new_model = model(arms, num_steps, num_runs,
                    gittins=False, given=True, 
                    BLASTS=False, multiBLASTS=False, 
                    multiTargetBLASTS=True, beta_len=beta_counts,
                    cutoff=1e-3, temperature=temperature)
    new_model.run_all()
    new_model.save_all_params(f"multi_target_len_{beta_counts}_temp_{temperature}.npz")

# plot = plotting_model(location="test_plotter.npz")
# plot.plot_multi_target(log2=True, start=0, end=100, cum=True, regular=False, log_beta=False, softmax=False, selected=True)