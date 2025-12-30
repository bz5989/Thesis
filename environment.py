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
        self.actions = np.zeros(num_steps)
        self.rewards = np.zeros(num_steps)
        self.regret = np.zeros(num_steps)
        self.optimal = np.zeros(num_steps)
        self.step = 0
        self.delta = delta
        self.beta_vals = np.zeros(num_steps)
        self.a_stars = np.zeros(num_steps)
        self.entropies = np.zeros(num_steps)
        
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
        self.step += 1

    def run(self):
        for i in range(self.num_steps):
            self.run_step()
        # print(self.regret)

    # resets environment (and agent)
    def reset(self):
        self.agent.reset()
        self.actions = np.zeros(self.num_steps)
        self.rewards = np.zeros(self.num_steps)
        self.regret = np.zeros(self.num_steps)
        self.optimal = np.zeros(self.num_steps)
        self.beta_vals = np.zeros(self.num_steps)
        self.a_stars = np.zeros(self.num_steps)
        self.entropies = np.zeros(self.num_steps)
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
        return (self.rewards, self.regret, self.optimal)

    def get_betas(self):
        return self.beta_vals
    
    def get_a_stars(self):
        return self.a_stars
    
    def get_entropy(self):
        return self.entropies