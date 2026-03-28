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
betas = np.logspace(0,3, beta_counts)
# betas = np.array([1, 10, 100, 1000])
# print(betas)
# betas = [10, 100, 1000]
beta_func_params = []

# temperatures = b
temperatures = [1e-4, 3e-3, 1e-3, 3e-2, 1e-2, 3e-1, 1e-1]
# run over many temperature values
for temperature in temperatures:
    new_model = model(arms, num_steps, num_runs,
                    gittins=False, given=True, 
                    BLASTS=False, multiBLASTS=False, 
                    multiTargetBLASTS=True, betas=betas,
                    cutoff=1e-3, temperature=temperature)
    new_model.run_all()
    new_model.save_all_params(f"1000_run_TS_criteria_multi_target_temperature_{temperature}.npz")

# plot = plotting_model(location="test_plotter.npz")
# plot.plot_multi_target(log2=True, start=0, end=100, cum=True, regular=False, log_beta=False, softmax=False, selected=True)