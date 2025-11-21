import numpy as np
from model import model
import random

seed = 35
random.seed(seed)
np.random.seed(seed)

arms = 2
num_steps = 100
num_runs = 1
betas = [1000]
beta_func_params = []

new_model = model(arms, num_steps, num_runs, gittins=False, given=True, 
                  BLASTS=True, betas=betas, adaBLASTS=True, beta_func_params=beta_func_params,
                  load_in=True, location="test.npz")

new_model.plot_all(log2=True, cum=False, ratio=False, plot_beta=True, plot_a_star=True)