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
num_runs = 50
beta_counts = 19
betas = np.logspace(-2,6, beta_counts)
# betas = [10, 100, 1000]
beta_func_params = []

# Stress tests
new_model = model(arms, num_steps, num_runs,
                  gittins=False, given=True, 
                  BLASTS=False, multiBLASTS=False, 
                  multiTargetBLASTS=True, betas=betas)


# run individually for each of the beta values (and store them into respective parameters)


new_model.run_all()
new_model.save_all_params("test.npz")

plot = plotting_model(location="test.npz")
plot.plot_multi_target(log2=True, start=0, end=100, regular=False, log_beta=True, softmax=True, selected=True)