from scipy.stats import entropy
import math
import numpy as np
# from functools import partial

# agent parameters:
# agent.arms, agent.agent_type (should be 'adaBLASTS')
# agent.Beta (2 x agent.arms)
# agent.num_iterations, agent.max_diff, agent.samples (various BLASTS parameters)
# agent.beta current beta value
# agent.beta_func (this)
# agent.time_step

def specificed_beta(agent, mult=1):
    if agent.time_step <= 70:
        return agent.time_step
    else:
        return 2 * agent.time_step

# Simple time-adaptive BLASTS
def beta_sqrt_t(agent, orig_beta=1):
    return math.sqrt(agent.time_step) * orig_beta

def beta_linear_t(agent, orig_beta=100):
    return agent.time_step * orig_beta

def beta_sq_t(agent, orig_beta=1000):
    return agent.time_step ** 2 * orig_beta

def beta_log_t(agent, orig_beta=1000):
    return math.log(agent.time_step) * orig_beta

def beta_exp_t(agent, orig_beta=100):
    return math.exp(agent.time_step / 10) * orig_beta

# Information-adaptive BLASTS
# Using Blahut-Arimoto + entropy to calculate current information
def beta_information_base(agent, mult=1, eps=1e-8):
    q_end = agent.BLA(agent.lam, agent.inf_samples) # shape = (agent.samples, agent.arms)
    # print(q_end)
    q_ave = np.average(q_end, axis=0)
    curr = entropy(q_ave)
    # print(curr)
    curr -= np.mean(entropy(q_end, axis=1))
    agent.a_star = curr
    if agent.time_step == 1:
        agent.total = curr
        # print("Total", agent.total)
    ret = mult * max(agent.total / (agent.total - curr + eps) - 1, 0)
    # print(curr)
    # print("lambda = {}".format(agent.lam))
    # print(q_end)
    # print("beta = {}".format(ret))
    return ret

def beta_information_neg_exp(agent, mult=1):
    q_end = agent.BLA(agent.lam, agent.inf_samples)
    q_ave = np.average(q_end, axis=0)
    curr = entropy(q_ave)
    curr -= np.mean(entropy(q_end, axis=1))
    agent.a_star = curr
    ret = mult * np.exp(-curr)
    return ret

def beta_information_time_scale(agent):
    ret = beta_information_base(agent)
    return ret * agent.time_step

def beta_information_info_scale(agent):
    ret = beta_information_base(agent)
    return ret * agent.total

def beta_information_sqrt_time_scale(agent):
    ret = beta_information_base(agent)
    return ret * agent.time_step ** 0.5

def beta_information_info_sq_scale(agent):
    ret = beta_information_base(agent)
    return ret * agent.total ** 2

def beta_information_v1(agent):
    ret = beta_information_base(agent, eps=1e-3)
    return ret

def beta_information_exp(agent):
    ret = beta_information_base(agent, eps=1e-3)
    ret = np.exp(ret) - 1
    return ret

def beta_information_sq(agent):
    ret = beta_information_base(agent, eps=1e-3)
    ret = ret ** 2
    return ret

def beta_information_sqrt(agent):
    ret = beta_information_base(agent, eps=1e-3)
    ret = np.sqrt(ret)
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