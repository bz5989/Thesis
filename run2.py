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
# epsilons = [0, 0.1, 0.5, 0.9, 1]
beta_counts = 19
betas = np.linspace(1,100, beta_counts)
# betas = [10, 100, 1000]
# label, function, [multiplier]
beta_func_params = [
    ("specificed_beta", specificed_beta),
]


# AdaBLASTS variation
# new_model = model(arms, num_steps, num_runs, gittins=False, given=True, 
#                   BLASTS=True, betas=betas, adaBLASTS=True, beta_func_params=beta_func_params)

# Stress tests
new_model = model(arms, num_steps, num_runs, stress=False, delta=0.2,
                  gittins=False, given=True, BLASTS=True, multiBLASTS=False, betas=betas,
                  adaBLASTS=False, beta_func_params=beta_func_params)


new_model.run_all()
new_model.save_all_params("test2.npz")

plot = plotting_model(location="test2.npz")
plot.plot_all(log2=True, cum=True, ratio=False, plot_beta=False, plot_a_star=False)