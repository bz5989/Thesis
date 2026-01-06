import ujson
import numpy as np
from agent import SimpleAgent, UCBAgent, TSAgent, GittinsAgent, BLASTSAgent, adaBLASTSAgent
from environment import environment
import matplotlib.pyplot as plt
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
                 BLASTS=False, adaBLASTS=False, 
                 betas=[], beta_func_params=[], 
                 regular=True, log2=False, cum=True, ratio=False, 
                 plot_beta=False, plot_a_star=False,
                 load_in=False, location="model_data.npz"):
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
            adaBLASTS (Boolean): Turn on/off adaBLASTS agent
            betas (float array): Beta values to run BLASTS with; requires BLASTS to be True
            beta_func_params (function array): Array of function tuples for adaBLASTS agent
            regular (Boolean): Turn on/off regular plot of regret
            log2 (Boolean): Turn on/off log_2 plot of regret
            cum (Boolean): Turn on/off plot of cumulative regret
            ratio (Boolean): Turn on/off plot of ratio of agents to gittins (requires gittins or given to be True)
            plot_beta (Boolean): Turn on/off plot of beta values (only valid when adaBLASTS and one beta_func)
        """

        if load_in:
            self.get_all_params(location)
            return

        self.arms = arms
        self.num_steps = num_steps
        self.num_runs = num_runs
        self.discount = 1 - 1 / num_steps
        self.stress = stress
        self.delta = delta
        self.given = given
        self.gittins = gittins
        self.adaBLASTS = adaBLASTS
        instances = []
        labels = []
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
        self.func_labels = []
        if self.adaBLASTS:
            for beta_func_param in beta_func_params:
                label, beta_func = beta_func_param
                adaBLASTS_agent = adaBLASTSAgent(arms, beta_func=beta_func)
                env = environment(adaBLASTS_agent, num_steps, stress, delta)
                instances.append(env)
                labels.append("adaBLASTS = {}".format(label))
                self.func_labels.append("adaBLASTS = {}".format(label))
        self.all_rewards = np.zeros((len(instances), num_runs, num_steps))
        self.all_regrets = np.zeros((len(instances), num_runs, num_steps))
        self.all_optimals = np.zeros((len(instances), num_runs, num_steps))
        self.all_a_stars = np.zeros((len(beta_func_params), num_runs, num_steps))
        self.all_betas = np.zeros((len(beta_func_params), num_runs, num_steps))
        self.entropies = np.zeros((num_runs, num_steps))
        self.instances = instances
        self.labels = np.array(labels)
        self.func_labels = np.array(self.func_labels)

    def save_all_params(self, filename):
        params = np.array([self.arms, self.gittins, self.given, self.where_gittins, 
                           self.num_steps, self.num_runs, self.stress, self.delta, self.adaBLASTS])
        np.savez(filename, 
                 rewards=self.all_rewards, regrets=self.all_regrets, optimals=self.all_optimals, 
                 a_stars=self.all_a_stars, betas=self.all_betas, entropies=self.entropies,
                 labels=self.labels, func_labels=self.func_labels, params=params)
        
    def get_all_params(self, filename):
        data = np.load(filename, allow_pickle=True)
        self.all_rewards = data['rewards']
        self.all_regrets = data['regrets']
        self.all_optimals = data['optimals']
        self.all_a_stars = data['a_stars']
        self.all_betas = data['betas']
        self.entropies = data['entropies']
        self.labels = data['labels']
        self.func_labels = data['func_labels']
        params = data['params']
        self.arms = int(params[0])
        self.gittins = bool(params[1])
        self.given = bool(params[2])
        self.where_gittins = int(params[3])
        self.num_steps = int(params[4])
        self.num_runs = int(params[5])
        self.stress = bool(params[6])
        self.delta = float(params[7])
        self.adaBLASTS = bool(params[8])

    # run all agents num_runs times for num_steps
    def run_all(self):
        c = 0
        for i in tqdm(range(len(self.instances))):
            instance = self.instances[i]
            print(instance.diff)
            for run in tqdm(range(self.num_runs)):
                instance.reset()
                instance.run()
                rewards, regret, optimal = instance.get_values()
                if (instance.agent.agent_type == 'adaBLASTS'):
                    self.all_betas[c][run] = instance.get_betas()
                    self.all_a_stars[c][run] = instance.get_a_stars()
                if (instance.agent.agent_type == 'gittins'):
                    self.entropies[run] = instance.get_entropy()
                self.all_rewards[i][run] = rewards
                # if self.labels[i] == 'gittins':
                #     self.all_regrets[i][run] = regret
                # else:
                #     self.all_regrets[i][run] = [v * (self.discount ** i) for (i, v) in enumerate(regret)]
                self.all_regrets[i][run] = regret
                self.all_optimals[i][run] = optimal
            if (instance.agent.agent_type == 'adaBLASTS'):
                c += 1
        # print(self.all_regrets)
        self.all_regrets *= self.discount_array()

    # generate discounting array [1, discount, discount**2, ... , discount**(num_steps - 1)]
    def discount_array(self):
        return np.array([self.discount ** i for i in range(self.num_steps)])

    # plot all agents
    def plot_all_from_step(self, step):
        # set the font size
        plt.rcParams.update({'font.size': 12})

        count = 0
        if self.regular:
            count += 1
        if self.log2:
            count += 1
        if self.cum:
            count += 1
        if self.ratio and (self.gittins or self.given):
            count += 1
        if self.plot_beta:
            count += 1
        if self.plot_a_star:
            count += 1
        if count == 0:
            return
        # print(count)
        fig, axs = plt.subplots(count, 1, figsize=(8, 9), squeeze=False)
        # print(axs)
        axs = [ax[0] for ax in axs]

        g = -1
        if self.regular:
            g += 1
            axs[g].set_title(f"Episodic Regret for {self.arms} bandits")
            # axs[g].set_xlim(left=step)
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                axs[g].plot(np.mean(self.all_regrets[i], axis=0), label=label)
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Average Regret")
            axs[g].legend(loc="best")

        if self.log2:
            g += 1
            axs[g].set_title(f"Log Episodic Regret for {self.arms} bandits")
            # axs[g].set_xlim(left=step)
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                axs[g].plot(np.log2(np.mean(self.all_regrets[i], axis=0)), label=label)
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Average Regret")
            axs[g].legend(loc="best")

        if self.cum:
            g += 1
            axs[g].set_title(f"% Cumulative Regret for {self.arms} bandits")
            # axs[g].set_xlim(left=step)
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                axs[g].plot(np.cumsum(np.mean(self.all_regrets[i], axis=0)), label=label)
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Cumulative Average Regret")
            # axs[1].legend(loc="best")

        if self.ratio and (self.gittins or self.given):
            g += 1
            # plot the regret ratio relative to gittins in the bottom subplot
            axs[g].set_title(f"% Relative Regret for {self.arms} bandits")
            # axs[2].set_xlim(left=step)
            axs[g].grid(True)
            gittins = np.mean(self.all_regrets[self.where_gittins], axis=0)
            for i, label in enumerate(self.labels):
                if i != self.where_gittins:
                    axs[g].plot(np.mean(self.all_regrets[i], axis=0) / gittins, label=label)
    
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Regret Ratio vs. Gittins")
            axs[g].legend(loc="best")

        if self.plot_beta:
            g += 1
            axs[g].set_title(f"% Plot beta tracker for {self.arms} bandits")
            axs[g].grid(True)

            invert_all_a_stars = 1 / (self.all_a_stars + 1e-6)
            # print(self.all_betas)
            for i, label in enumerate(self.func_labels):
                axs[g].plot(np.log(np.mean(self.all_betas[i], axis=0)), label=label)
                # axs[g].plot(np.mean(invert_all_a_stars[i], axis=0), label="1 / a*")
                # axs[g].plot(np.mean(np.log(self.all_betas[i]), axis=0), label="log")
                # axs[g].plot(np.mean(np.sqrt(self.all_betas[i]), axis=0), label="sqrt")
                # axs[g].fill_between(x = range(0, 100), y1=np.log2(np.mean(self.all_betas[i], axis=0) - np.std(self.all_betas[i], axis=0)), y2=np.log2(np.mean(self.all_betas[i], axis=0) + np.std(self.all_betas[i], axis=0)), label=label)
            # axs[g].plot(np.mean(self.all_betas, axis=0))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Beta")

            # axs[g].set_yscale('log')
            # axs[g].set_ylim(top=1000)

            axs[g].legend(loc="best")
        
        if self.plot_a_star:
            g += 1
            axs[g].set_title(f"% Plot a* tracker for {self.arms} bandits")
            axs[g].grid(True)
            # print(self.all_betas)
            for i, label in enumerate(self.func_labels):
                axs[g].plot(np.mean(self.all_a_stars[i], axis=0), label=label)
            # axs[g].plot(np.mean(self.all_betas, axis=0))
            if self.gittins or self.given:
                entropies = self.entropies
                # print(np.mean(entropies, axis=0))
                axs[g].plot(np.mean(entropies, axis=0), label="Gittins")
            # axs[g].set_yscale('log')
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Difference in Entropies")
            axs[g].legend(loc="best")

        # use a color map to distinguish between the lines in the plot
        plt.set_cmap('tab10')

        plt.show()

    # plot all agents
    def plot_all(self, regular=True, log2=False, cum=False, ratio=False, plot_beta=False, plot_a_star=False):
        self.regular = regular
        self.log2 = log2
        self.cum = cum
        self.ratio = ratio
        self.plot_beta = plot_beta
        self.plot_a_star = plot_a_star
        if self.adaBLASTS == False:
            self.plot_beta = False
            self.plot_a_star = False
        self.plot_all_from_step(0)