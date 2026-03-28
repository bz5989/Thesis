import numpy as np

class environment:
    def __init__(self, agent, num_steps, stress, delta):
        """
        Initializes an environment for a bandit agent

        Args: 
            agent (agent): The agent we are running this environment for
            num_steps (int): Number of steps to run an agent
            stress (Boolean): Whether or not to have a specified stress test
            delta (float): Stress test parameter that determines distance from 0.5 value is in [0–0.5]
        """
        self.agent = agent
        self.stress = stress
        self.num_steps = num_steps
        if self.agent.multi:
            self.multi_actions = np.zeros((num_steps, self.agent.beta_counts))
            self.multi_rewards = np.zeros((num_steps, self.agent.beta_counts))
            self.multi_regret = np.zeros((num_steps, self.agent.beta_counts))
            self.multi_optimal = np.zeros((num_steps, self.agent.beta_counts))
        else:
            self.actions = np.zeros(num_steps)
            self.rewards = np.zeros(num_steps)
            self.regret = np.zeros(num_steps)
            self.optimal = np.zeros(num_steps)
            self.beta_vals = np.zeros(num_steps)
            self.a_stars = np.zeros(num_steps)
            self.entropies = np.zeros(num_steps)
            self.selected_targets = np.ones((num_steps, 1), dtype=bool)
            if self.agent.agent_type == 'multiTargetBLASTS':
                self.selected_targets = np.ones((num_steps, len(self.agent.betas)), dtype=bool)
                self.softmax_values = np.zeros((num_steps, len(self.agent.betas)))
                self.rates = np.zeros((num_steps, len(self.agent.betas)))
            self.log_betas = np.zeros(num_steps)
            self.softmax_entropies = np.zeros(num_steps)
            self.chosen_targets = np.zeros(num_steps)
            self.TS_counter = np.zeros(num_steps)

        self.step = 0
        self.delta = delta
        
        if stress:
            good = 0.5 + delta
            bad = 0.5 - delta
            q_star = np.zeros(self.agent.arms)
            q_star.fill(bad)
            q_star[int(self.agent.arms * np.random.rand())] = good
            self.q_star = q_star
        else:
            self.q_star = np.array(np.random.rand(self.agent.arms))
            # print(self.q_star[1] - self.q_star[0])
        self.optimum = np.argmax(self.q_star)
        self.diff = 2 * self.optimum - np.sum(self.q_star)

    # runs an agent for one step
    def run_step(self):
        # if self.time == self.num_steps:
        #     return "Maxed out on number of steps"
        action = self.agent.select_action()
        reward = 0
        if np.random.rand() < self.q_star[action]:
            reward = 1
        self.agent.update_beliefs(action, reward)
        self.actions[self.step] = action
        self.rewards[self.step] = reward
        self.regret[self.step] = self.q_star[self.optimum] - self.q_star[action]
        if action == self.optimum:
            self.optimal[self.step] = 1
        if self.agent.agent_type == 'adaBLASTS':
            self.beta_vals[self.step] = self.agent.beta
            self.a_stars[self.step] = self.agent.a_star
        if self.agent.agent_type == 'gittins':
            self.entropies[self.step] = self.agent.entropy
        if self.agent.agent_type == 'multiTargetBLASTS':
            # print(self.agent.valid_positions)
            self.selected_targets[self.step] = self.agent.valid_positions
            self.rates[self.step] = self.agent.rate
            self.log_betas[self.step] = np.log(np.count_nonzero(self.agent.valid_positions))
            self.softmax_entropies[self.step] = self.agent.softmax_entropy
            self.chosen_targets[self.step] = self.agent.chosen_target
            # print('\n',self.chosen_targets[self.step],'\n')
            self.softmax_values[self.step][self.agent.valid_positions] = self.agent.softmax_values
            self.TS_counter[self.step] = self.agent.TS_counter
        self.step += 1
    
    def multi_run_step(self):
        actions = self.agent.select_actions()
        reward = np.zeros(self.agent.beta_counts)
        for i in range(self.agent.beta_counts):
            if np.random.rand() < self.q_star[actions[i]]:
                reward[i] = 1
        self.agent.update_beliefs(actions, reward)
        self.multi_actions[self.step] = actions
        self.multi_rewards[self.step] = reward
        self.multi_regret[self.step] = [self.q_star[self.optimum] - self.q_star[actions[i]] for i in range(self.agent.beta_counts)]
        # print(self.multi_regret[self.step])
        for i in range(self.agent.beta_counts):
            if actions[i] == self.optimum:
                self.multi_optimal[self.step][i] = 1
        self.step += 1

    def run(self):
        if self.agent.multi:
            for i in range(self.num_steps):
                self.multi_run_step()
        else:
            for i in range(self.num_steps):
                self.run_step()
        # print(self.regret)

    # resets environment (and agent)
    def reset(self):
        self.agent.reset()
        if self.agent.multi:
            self.multi_actions = np.zeros((self.num_steps, self.agent.beta_counts))
            self.multi_rewards = np.zeros((self.num_steps, self.agent.beta_counts))
            self.multi_regret = np.zeros((self.num_steps, self.agent.beta_counts))
            self.multi_optimal = np.zeros((self.num_steps, self.agent.beta_counts))
        else:
            self.actions = np.zeros(self.num_steps)
            self.rewards = np.zeros(self.num_steps)
            self.regret = np.zeros(self.num_steps)
            self.optimal = np.zeros(self.num_steps)
            self.beta_vals = np.zeros(self.num_steps)
            self.a_stars = np.zeros(self.num_steps)
            self.entropies = np.zeros(self.num_steps)
            if self.agent.agent_type == 'multiTargetBLASTS':
                self.selected_targets = np.ones((self.num_steps, len(self.agent.betas)), dtype=bool)
                self.softmax_values = np.zeros((self.num_steps, len(self.agent.betas)))
                self.rates = np.zeros((self.num_steps, len(self.agent.betas)))
            self.log_betas = np.zeros(self.num_steps)
            self.softmax_entropies = np.zeros(self.num_steps)
            self.chosen_targets = np.zeros(self.num_steps)
            self.TS_counter = np.zeros(self.num_steps)

        self.step = 0
        if self.stress:
            good = 0.5 + self.delta
            bad = 0.5 - self.delta
            q_star = np.zeros(self.agent.arms)
            q_star.fill(bad)
            q_star[int(self.agent.arms * np.random.rand())] = good
            self.q_star = q_star
        else:
            self.q_star = np.array(np.random.rand(self.agent.arms))
        self.optimum = np.argmax(self.q_star)
        self.diff = 2 * self.optimum - np.sum(self.q_star)

    # get parameters for rewards, regret, and optimal selection rates
    def get_values(self):
        if self.agent.multi:
            return (self.multi_rewards, self.multi_regret, self.multi_optimal)
        return (self.rewards, self.regret, self.optimal)

    def get_betas(self):
        return self.beta_vals
    
    def get_a_stars(self):
        return self.a_stars
    
    def get_entropy(self):
        return self.entropies
    
    def get_selected_targets(self):
        return self.selected_targets
    
    def get_softmax_entropies(self):
        return self.softmax_entropies
    
    def get_softmax_values(self):
        return self.softmax_values
    
    def get_rates(self):
        return self.rates
    
    def get_chosen_targets(self):
        return self.chosen_targets
    
    def get_TS_counter(self):
        return self.TS_counter