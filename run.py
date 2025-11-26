from scipy.stats import entropy
import numpy as np
from model import model
import math
import random
from functools import partial

# agent parameters:
# agent.arms, agent.agent_type (should be 'adaBLASTS')
# agent.Beta (2 x agent.arms)
# agent.num_iterations, agent.max_diff, agent.samples (various BLASTS parameters)
# agent.beta current beta value
# agent.beta_func (this)
# agent.time_step
# agent.information

def beta_sqrt_t(agent, orig_beta=1):
    return math.sqrt(agent.time_step) * orig_beta

def beta_linear_t(agent, orig_beta=100):
    return agent.time_step * orig_beta

def beta_sq_t(agent, orig_beta=1000):
    return agent.time_step ** 2 * orig_beta

def beta_log_t(agent, orig_beta=1000):
    return math.log(agent.time_step) * orig_beta

def beta_information_base(agent, mult=1):
    q_end = agent.BLA(agent.lam, agent.inf_samples) # shape = (agent.samples, agent.arms)
    q_ave = np.average(q_end, axis=0)
    curr = entropy(q_ave)
    curr -= np.mean(entropy(q_end, axis=1))
    agent.a_star = curr
    if agent.time_step == 1:
        agent.total = curr
    ret = mult * max(agent.total / (curr + 1e-8) - 1, 0)
    # print(curr)
    # print("lambda = {}".format(agent.lam))
    # print(q_end)
    # print("beta = {}".format(ret))
    return ret

def beta_information_scaled(agent, mult=1):
    q_end = agent.BLA(agent.lam) # shape = (agent.samples, agent.arms)
    q_ave = np.average(q_end, axis=0)
    curr = entropy(q_ave)
    curr -= np.mean(entropy(q_end, axis=1))
    if agent.time_step == 1:
        agent.total = curr
    ret = mult * max(agent.total * agent.total / (curr + 1e-8) - 1, 0)
    # print(curr)
    # print("lambda = {}".format(agent.lam))
    # print(q_end)
    # print("beta = {}".format(ret))
    return ret


def beta_information_v1(agent):
    q_end = agent.BLA(agent.lam) # shape = (agent.samples, agent.arms)
    q_ave = np.average(q_end, axis=0)
    curr = entropy(q_ave)
    curr -= np.mean(entropy(q_end, axis=1))
    if agent.time_step == 1:
        agent.total = curr
    ret = max(agent.total / (curr + 1e-3), 0)
    # print("beta = {}".format(ret))
    return ret

def beta_information_exp(agent):
    q_end = agent.BLA(agent.lam) # shape = (agent.samples, agent.arms)
    q_ave = np.average(q_end, axis=0)
    # print(np.shape(q_ave))
    curr = entropy(q_ave)
    # print(curr)
    curr -= np.mean(entropy(q_end, axis=1))
    # print(curr)
    if agent.time_step == 1:
        agent.total = curr
    # print(q_ave)
    # print(q_end)
    # print(curr)
    ret = np.exp(max(agent.total / (curr + 1e-3), 0)) - 1
    # print("beta = {}".format(ret))
    return ret

def beta_information_sq(agent):
    q_end = agent.BLA(agent.lam) # shape = (agent.samples, agent.arms)
    q_ave = np.average(q_end, axis=0)
    # print(np.shape(q_ave))
    curr = entropy(q_ave)
    # print(curr)
    curr -= np.mean(entropy(q_end, axis=1))
    # print(curr)
    if agent.time_step == 1:
        agent.total = curr
    # print(q_ave)
    # print(q_end)
    # print(curr)
    ret = (max(agent.total / (curr + 1e-3), 0)) ** 2
    # print("beta = {}".format(ret))
    return ret

def beta_information_v3(agent):
    q_end = agent.BLA(agent.lam) # shape = (agent.samples, agent.arms)
    q_ave = np.average(q_end, axis=0)
    # print(np.shape(q_ave))
    curr = entropy(q_ave)
    # print(curr)
    curr -= np.mean(entropy(q_end, axis=1))
    print(curr)
    if agent.time_step == 1:
        agent.total = curr
    # print(q_ave)
    # print(q_end)
    print(curr)
    ret = np.exp(max(agent.total / (curr + 1e-3), 0)) - 1
    # print("beta = {}".format(ret))
    return ret

def beta_unknown_tot(agent):
    prior = agent.lam
    next = prior
    q_end = agent.BLA(next) # shape = (agent.samples, agent.arms)
    q_ave = np.average(q_end, axis=0)
    # print(np.shape(q_ave))
    curr = entropy(q_ave)
    if agent.time_step == 1:
        agent.total = curr
    return agent.total / (curr + 1e-8) - 1
    
    # estimate BA gain, then binary search
    return 0

seed = 58
random.seed(seed)
np.random.seed(seed)

arms = 2
num_steps = 100
num_runs = 20
# epsilons = [0, 0.1, 0.5, 0.9, 1]
# beta_counts = 3
# betas = np.logspace(-2,4, beta_counts)
betas = [1000]
# label, function, [multiplier]
beta_func_params = [
    # ("1_sq", beta_sq_t),
    # ("100_linear", beta_linear_t),
    # ("1000_sqrt", beta_sqrt_t),
    # ("base", beta_information_base),
    # ("v1", beta_information_v1),
    # ("exp", beta_information_exp),
    # ("sq", beta_information_sq)
    ("{}".format(j), partial(beta_information_base, mult=j)) for j in [1, 10]
]

# print(beta_func_params)

new_model = model(arms, num_steps, num_runs, gittins=False, given=True, 
                  BLASTS=True, betas=betas, adaBLASTS=True, beta_func_params=beta_func_params)

new_model.run_all()
new_model.save_all_params("test.npz")
new_model.plot_all(log2=True, cum=False, ratio=False, plot_beta=True, plot_a_star=True)