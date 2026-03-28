import numpy as np
from model import model
from plotter import plotting_model
from functools import partial
from beta_funcs import *
import random

seed = 67
random.seed(seed)
np.random.seed(seed)

arms = 10
num_steps = 100
num_runs = 5000
# epsilons = [0, 0.1, 0.5, 0.9, 1]
beta_counts = 4
# betas = np.logspace(-1,5, beta_counts)
betas = [1, 10, 100, 1000]
# label, function, [multiplier]
beta_func_params = [
    # ("sq_t(10)", partial(beta_sq_t, orig_beta=10)),
    # ("sq_t(100)", partial(beta_sq_t, orig_beta=100)),
    # ("sq_t(1000)", partial(beta_sq_t, orig_beta=1000)),
    # ("linear_t(10)", partial(beta_linear_t, orig_beta=10)),
    # ("linear_t(100)", partial(beta_linear_t, orig_beta=100)),
    # ("linear_t(1000)", partial(beta_linear_t, orig_beta=1000)),
    # ("sqrt_t(10)", partial(beta_sqrt_t, orig_beta=10)),
    # ("sqrt_t(100)", partial(beta_sqrt_t, orig_beta=100)),
    # ("sqrt_t(1000)", partial(beta_sqrt_t, orig_beta=1000)),
    # ("exp_t(10)", partial(beta_exp_t, orig_beta=10)),
    # ("exp_t(100)", partial(beta_exp_t, orig_beta=100)),
    # ("exp_t(1000)", partial(beta_exp_t, orig_beta=1000)),
    # ("v1", beta_information_v1),
    # ("base", beta_information_base),
    # ("sq", beta_information_sq),
    # ("sqrt", beta_information_sqrt),
    # ("neg_exp", beta_information_neg_exp),
    # ("exp", beta_information_exp),
    # ("scaled_t", beta_information_time_scale),
    # ("scaled_tot2", beta_information_info_sq_scale),
    # ("scaled_tot", beta_information_info_scale)
    # ("base_1", beta_information_base),
    # ("{}".format(1), partial(beta_information_base, mult=1))
]


# AdaBLASTS variation
# new_model = model(arms, num_steps, num_runs, gittins=False, given=True, 
#                   BLASTS=True, betas=betas, adaBLASTS=True, beta_func_params=beta_func_params)

# Stress tests
new_model = model(arms, num_steps, num_runs, stress=False, delta=0.03,
                  gittins=False, given=True, BLASTS=True, multiBLASTS=False, multiTargetBLASTS=False, betas=betas,
                  adaBLASTS=False, beta_func_params=beta_func_params,
                  RDTS=False, distortions=[0.1, 0.5, 1.0])


# run individually for each of the beta values (and store them into respective parameters)


new_model.run_all()
new_model.save_all_params("test.npz")

plot = plotting_model(location="test.npz")
plot.plot_all(log2=True, cum=True, ratio=False, plot_beta=False, plot_a_star=False)