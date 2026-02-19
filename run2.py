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
num_runs = 200
# epsilons = [0, 0.1, 0.5, 0.9, 1]
beta_counts = 19
betas = np.logspace(-4,4, beta_counts)
# betas = [10, 100, 1000]
# label, function, [multiplier]
beta_func_params = [
    ("1_sq", beta_sq_t),
    # ("100_linear", beta_linear_t),
    # ("1000_sqrt", beta_sqrt_t),
    # ("v1", beta_information_v1),
    # ("exp", beta_exp_t),
    # ("neg_exp", beta_information_neg_exp),
    # ("exp", beta_information_exp),
    # ("sq", beta_information_sq)
    # ("scaled_t", beta_information_time_scale),
    # ("scaled_tot2", beta_information_info_sq_scale),
    # ("scaled_tot", beta_information_info_scale),
    # ("base", beta_information_base),
    # ("base_1", beta_information_base),
    # ("{}".format(1), partial(beta_information_base, mult=1))
]


# AdaBLASTS variation
# new_model = model(arms, num_steps, num_runs, gittins=False, given=True, 
#                   BLASTS=True, betas=betas, adaBLASTS=True, beta_func_params=beta_func_params)

# Stress tests
new_model = model(arms, num_steps, num_runs, stress=False, delta=0.2,
                  gittins=False, given=True, BLASTS=True, multiBLASTS=False, betas=betas,
                  adaBLASTS=False, beta_func_params=beta_func_params,
                  RDTS=False, distortions=[0.1, 0.5, 1.0])


new_model.run_all()
new_model.save_all_params("test.npz")

plot = plotting_model(location="test.npz")
plot.plot_all(log2=True, cum=True, ratio=False, plot_beta=False, plot_a_star=False)