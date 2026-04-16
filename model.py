import ujson
import numpy as np
from agent import SimpleAgent, UCBAgent, TSAgent, GittinsAgent, BLASTSAgent, multiBLASTSAgent, adaBLASTSAgent, multiTargetBLASTSAgent, RDTSAgent
from environment import environment
import math
from tqdm import tqdm

def load_from_disk(horizon):
    """
    Args: 
        horizon (int): length of horizon

    Returns:
        indices (dict): returns calculated gittins indice value function
    """
    with open(f"gittins/gittins_{horizon}.json", 'r') as f:
        content = ujson.loads(f.read())
        ret = {}
        for key in content:
            ret[eval(key)] = content[key]
        return ret
    
def convert_to_np(indices):
    """
    Args: 
        indices (dict):

    Returns:
        np_indices (nparray): returns calculated gittins indice value function
    """
    a = int(math.sqrt(len(indices))) // 3
    np_indices = np.zeros((a + 2, a + 2))
    for state in indices:
        x, y = state
        if x <= a + 1 and y <= a + 1:
            np_indices[x][y] = indices[state]
    return np_indices

def load_np_from_disk(horizon):
    """
    Args: 
        horizon (int): length of horizon

    Returns:
        indices (dict): returns calculated gittins indice value function
    """
    arr = np.load(f"gittins/gittins_{horizon}.npy")
    return arr

def load_given(discount):
    return np.load(f"gittins/gittins_idxs_{discount}.npy")

class model:
    def __init__(self, arms=2, num_steps=50, num_runs=500, stress=False, delta=0.2, 
                 simple=False, epsilons=[], UCB=False, 
                 TS=False, gittins=False, given=False, 
                 BLASTS=False, multiBLASTS=False, adaBLASTS=False, 
                 multiTargetBLASTS=False, cutoff=0.01, temperature=1,
                 betas=[], beta_len=0,beta_func_params=[],
                 RDTS=False, distortions=[]):
        """
        Initializes an environment for a bandit agent

        Args: 
            arms (int): Number of arms each agent should have
            num_steps (int): Number of steps to run each agent for (also the horizon)
            num_runs (int): Number of times to runs to average each agent over
            stress (Boolean): Turn on/off stress test of agent
            delta (float): Stress parameter (0 <= delta <= 0.5); requires stress to be True
            simple (Boolean): Turn on/off epsilon-exploration agents 
            epsilons (int array): Epsilon values to run simple with; requires simple to be True
            UCB (Boolean): Turn on/off upper-confidence-bound agent
            TS (Boolean): Turn on/off Thompson-Sampling agent
            gittins (Boolean): Turn on/off gittins-indice agent (self-calculated gittins)
            given (Boolean): Turn on/off gittins-indice agent (Dilip-provided gittins)
            BLASTS (Boolean): Turn on/off BLASTS agent
            multiBLASTS (Boolean): Turn on/off multiBLASTS agent
            adaBLASTS (Boolean): Turn on/off adaBLASTS agent
            betas (float array): Beta values to run BLASTS with; requires BLASTS to be True
            beta_func_params (function array): Array of function tuples for adaBLASTS agent
        """

        self.arms = arms
        self.num_steps = num_steps
        self.num_runs = num_runs
        self.discount = 1 - 1 / num_steps
        self.stress = stress
        self.delta = delta
        self.given = given
        self.gittins = gittins
        self.where_gittins = 0
        self.betas = betas
        self.beta_len = beta_len
        self.adaBLASTS = adaBLASTS
        self.multiBLASTS = multiBLASTS
        self.multiTargetBLASTS = multiTargetBLASTS
        self.multi = multiBLASTS
        instances = []
        labels = []
        if multiBLASTS:
            BLASTS = False
        if simple:
            for epsilon in epsilons:
                simple_agent = SimpleAgent(arms, epsilon=epsilon)
                env = environment(simple_agent, num_steps, stress, delta)
                instances.append(env)
                labels.append("epsilon = {}".format(epsilon))
        if UCB:
            UCB_agent = UCBAgent(arms)
            env = environment(UCB_agent, num_steps, stress, delta)
            instances.append(env)
            labels.append("UCB")
        if TS:
            TS_agent = TSAgent( arms)
            env = environment(TS_agent, num_steps, stress, delta)
            instances.append(env)
            labels.append("TS")
        if given:
            if self.num_steps == 20:
                horizon = 0.95
            elif self.num_steps == 50:
                horizon = 0.98
            elif self.num_steps == 100:
                horizon = 0.99
            gittins_indices = load_given(horizon)
            gittins_agent = GittinsAgent(arms, gittins_indices=gittins_indices)
            env = environment(gittins_agent, num_steps, stress, delta)
            instances.append(env)
            self.where_gittins = len(labels)
            labels.append("gittins_dilip")   
        if gittins:
            gittins_indices = load_np_from_disk(self.num_steps)
            # gittins_indices = load_from_disk(self.num_steps)
            gittins_agent = GittinsAgent(arms, gittins_indices=gittins_indices)
            env = environment(gittins_agent, num_steps, stress, delta)
            instances.append(env)
            self.where_gittins = len(labels)
            labels.append("gittins")
        if BLASTS:
            for beta in betas:
                BLASTS_agent = BLASTSAgent(arms, beta=beta)
                env = environment(BLASTS_agent, num_steps, stress, delta)
                instances.append(env)
                labels.append("beta = {}".format(beta))
        if multiBLASTS:
            multiBLASTS_agent = multiBLASTSAgent(arms, betas=betas)
            env = environment(multiBLASTS_agent, num_steps, stress, delta)
            instances.append(env)
            labels.append("multiBLASTS")
        self.func_labels = []
        if self.adaBLASTS:
            for beta_func_param in beta_func_params:
                label, beta_func = beta_func_param
                adaBLASTS_agent = adaBLASTSAgent(arms, beta_func=beta_func)
                env = environment(adaBLASTS_agent, num_steps, stress, delta)
                instances.append(env)
                labels.append("adaBLASTS = {}".format(label))
                self.func_labels.append("adaBLASTS = {}".format(label))
        if multiTargetBLASTS:
            if betas == [] and beta_len > 0:
                multiTargetBLASTS_agent = multiTargetBLASTSAgent(arms, beta_len=beta_len, cutoff=cutoff, temperature=temperature)
                betas = multiTargetBLASTS_agent.betas
                env = environment(multiTargetBLASTS_agent, num_steps, stress, delta)
                instances.append(env)
                labels.append("multiTargetBLASTS, len={}".format(beta_len))
            else:
                beta_len = len(betas)
                multiTargetBLASTS_agent = multiTargetBLASTSAgent(arms, betas=betas, cutoff=cutoff, temperature=temperature)
                env = environment(multiTargetBLASTS_agent, num_steps, stress, delta)
                instances.append(env)
                labels.append("multiTargetBLASTS")
        if RDTS:
            for distortion in distortions:
                RDTS_agent = RDTSAgent(arms, distortion=distortion)
                env = environment(RDTS_agent, num_steps, stress, delta)
                instances.append(env)
                labels.append("RDTS = {}".format(distortion))
        self.all_rewards = np.zeros((len(instances), num_runs, num_steps))
        self.all_regrets = np.zeros((len(instances), num_runs, num_steps))
        self.all_optimals = np.zeros((len(instances), num_runs, num_steps))
        self.multi_rewards = np.zeros((len(betas), num_runs, num_steps))
        self.multi_regrets = np.zeros((len(betas), num_runs, num_steps))
        self.multi_optimals = np.zeros((len(betas), num_runs, num_steps))
        self.all_a_stars = np.zeros((len(beta_func_params), num_runs, num_steps))
        self.all_betas = np.zeros((len(beta_func_params), num_runs, num_steps))
        self.entropies = np.zeros((num_runs, num_steps))
        self.instances = instances
        self.labels = np.array(labels)
        self.func_labels = np.array(self.func_labels)
        self.selected_targets = np.ones((num_runs, num_steps, len(betas)), dtype=bool)
        self.rates = np.zeros((num_runs, num_steps, len(betas)))
        self.chosen_targets = np.zeros((num_runs, num_steps))
        self.log_betas = np.zeros((num_runs, num_steps))
        self.softmax_entropies = np.zeros((num_runs, num_steps))
        self.TS_counter = np.zeros((num_runs, num_steps))

    def save_all_params(self, filename):
        params = np.array([self.arms, self.gittins, self.given, self.where_gittins, 
                           self.num_steps, self.num_runs, self.stress, self.delta, 
                           self.multiBLASTS, self.multiTargetBLASTS, self.adaBLASTS])
        
        np.savez(filename, 
                rewards=self.all_rewards, regrets=self.all_regrets, optimals=self.all_optimals, 
                a_stars=self.all_a_stars, betas=self.all_betas, entropies=self.entropies,
                labels=self.labels, func_labels=self.func_labels, multi_labels=self.betas, params=params,
                multi_rewards=self.multi_rewards, multi_regrets=self.multi_regrets, multi_optimals=self.multi_optimals,
                # these require multiTargetBLASTS and more recent versions to work (comment out if using npz from older runs)
                selected_targets=self.selected_targets, rates=self.rates, chosen_targets=self.chosen_targets,
                log_betas=self.log_betas, softmax_entropies=self.softmax_entropies, TS_counter=self.TS_counter)

    # run all agents num_runs times for num_steps
    def run_all(self):
        c = 0
        for i in tqdm(range(len(self.instances))):
            instance = self.instances[i]
            if instance.agent.multi:
                for run in tqdm(range(self.num_runs)):
                    instance.reset()
                    instance.run()
                    multi_rewards, multi_regret, multi_optimal = instance.get_values()
                    # print(multi_regret)
                    # each are form [step_count, beta_count]
                    # multi is of form [beta_count, run_count, step_count]
                    self.multi_rewards[:,run,:] = multi_rewards.T
                    self.multi_regrets[:,run,:] = multi_regret.T
                    self.multi_optimals[:,run,:] = multi_optimal.T
                self.multi_regrets *= self.discount_array()
            else:
                for run in tqdm(range(self.num_runs)):
                    instance.reset()
                    # check for stress test values
                    # print(instance.q_star)
                    instance.run()
                    rewards, regret, optimal = instance.get_values()
                    if (instance.agent.agent_type == 'adaBLASTS'):
                        self.all_betas[c][run] = instance.get_betas()
                        self.all_a_stars[c][run] = instance.get_a_stars()
                    self.all_rewards[i][run] = rewards
                    # if self.labels[i] == 'gittins':
                    #     self.all_regrets[i][run] = regret
                    # else:
                    #     self.all_regrets[i][run] = [v * (self.discount ** i) for (i, v) in enumerate(regret)]
                    self.all_regrets[i][run] = regret
                    if (instance.agent.agent_type == 'gittins' or instance.agent.agent_type == 'gittins_dilip'):
                        self.entropies[run] = instance.get_entropy()
                        # self.all_regrets[i][run] /= self.discount_array()
                    self.all_optimals[i][run] = optimal
                    if (instance.agent.agent_type == 'multiTargetBLASTS'):
                        self.selected_targets[run] = instance.get_selected_targets()
                        self.rates[run] = instance.get_rates()
                        self.chosen_targets[run] = instance.get_chosen_targets()
                        # print(instance.get_selected_targets())
                        self.log_betas[run] = np.log(np.sum(instance.get_selected_targets(), axis=1))
                        self.softmax_entropies[run] = instance.get_softmax_entropies()
                        self.TS_counter[run] = instance.get_TS_counter()
                if (instance.agent.agent_type == 'adaBLASTS'):
                    c += 1
        # print(self.all_regrets)
        self.all_regrets *= self.discount_array()

    # generate discounting array [1, discount, discount**2, ... , discount**(num_steps - 1)]
    def discount_array(self):
        return np.array([self.discount ** i for i in range(self.num_steps)])