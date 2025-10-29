import numpy as np
import math

class agent:
    def __init__(self, agent_type, n, **extras):
        """
        Initializes a generic agent with 'n' arms

        Args:
            agent_type (string): describes type, currently supports: 'simple', 'UCB', 'TS', 'BLASTS', 'gittins', 'adaBLASTS'
            n (int): The number of arms in the bandit problem.
            extras (varies):
                if simple: extras = epsilon
                if gittins: extras = gittins_indices array
                if BLASTS: extras = (num_steps, max_diff, samples, beta)
                if adaBLASTS: extras = (num_steps, max_diff, samples, beta_function)

            add another agent type -> adaptive_BLASTS (function of beta over time)
            
        """
        self.agent_type = agent_type
        self.arms = n
        # base setup
        if agent_type in ['simple', 'UCB']:
            self.Q = np.zeros(n)
            self.select_counts = np.zeros(n)
        if agent_type == 'UCB':
            self.time_step = 0
        if agent_type in ['TS', 'gittins', 'BLASTS', 'adaBLASTS']:
            self.Beta = np.ones((2, n))
        # extras
        if agent_type == 'simple':
            self.epsilon = extras['epsilon']
        if agent_type == 'gittins':
            self.gittins_indices = extras['gittins_indices']
        if agent_type in ['BLASTS', 'adaBLASTS']:
            if 'num_iterations' in extras:
                self.num_iterations = extras['num_iterations']
            else:
                self.num_iterations = 10000
            if 'max_diff' in extras:
                self.max_diff = extras['max_diff']
            else:
                self.max_diff = 1e-5
            if 'samples' in extras:
                self.samples = extras['samples']
            else:
                self.samples = 32
        if agent_type == 'BLASTS':
            self.beta = extras['beta']
        if agent_type == 'adaBLASTS':
            self.beta_func = extras['beta_func']
            self.time_step = 1
            self.beta = self.beta_func(self)

    # Resets agent to initial state
    def reset(self):
        if self.agent_type in ['simple', 'UCB']:
            self.Q = np.zeros(self.arms)
            self.select_counts = np.zeros(self.arms)
        if self.agent_type in ['UCB']:
            self.time_step = 0
        if self.agent_type in ['TS', 'gittins', 'BLASTS', 'adaBLASTS']:
            self.Beta = np.ones((2, self.arms))
        if self.agent_type == ['adaBLASTS']:
            self.time_step = 1

    # Selects an action for the agent to take
    def select_action(self):
        # Selects the action based on its current estimates of the mean rewards for each arm (Q).
        if self.agent_type == 'simple':
            if np.random.rand() < self.epsilon:
                action = np.random.randint(self.arms)
            else:
                maxQ = np.max(self.Q)
                best = np.where(self.Q == maxQ)[0]
                if len(best) > 1:
                    action = np.random.choice(best)
                else:
                    action = best[0]
            return action
        # Selects the action based on the UCB function
        elif self.agent_type == 'UCB':
            UCB = np.zeros(self.arms)
            UCB.fill(math.sqrt(self.time_step))
            for i in range(self.arms):
                if self.select_counts[i] > 0:
                    UCB[i] /= math.sqrt(self.select_counts[i])
                else:
                    UCB[i] = 1_000
                UCB[i] += self.Q[i]
            self.time_step += 1
            return np.argmax(UCB)
        # Selects the action using Thompson Sampling
        elif self.agent_type == 'TS':
            mean_rewards = np.random.beta(self.Beta[0], self.Beta[1])
            return np.argmax(mean_rewards)
        # Selects the optimal action given the gittins indice states
        elif self.agent_type == 'gittins':
            index = 0
            likelihood = 0
            for i in range(self.arms):
                # curr = self.gittins_indices[(self.Beta[0][i], self.Beta[1][i])]
                curr = self.gittins_indices[int(self.Beta[0][i]), int(self.Beta[1][i])]
                if curr > likelihood:
                    index = i
                    likelihood = curr
            return index
        # Runs Blahut-Arimoto with uniform empirical distribution and distortion matrix D (N x k matrix)
        elif self.agent_type == 'BLASTS':
            q_end = self.BLA(self.beta)
            choice = int(self.samples * np.random.rand())
            q_choice = q_end[choice]
            if not np.isclose(1, np.sum(q_choice)):
                q_choice /= np.sum(q_choice)
            action = np.random.choice(self.arms, p=q_choice)
            return action
        elif self.agent_type == 'adaBLASTS':
            self.beta = self.beta_func(self)
            q_end = self.BLA(self.beta)
            choice = int(self.samples * np.random.rand())
            q_choice = q_end[choice]
            if not np.isclose(1, np.sum(q_choice)):
                q_choice /= np.sum(q_choice)
            action = np.random.choice(self.arms, p=q_choice)
            self.time_step += 1
            return action
        return 0

    def BLA(self, lam):
        samples = [] # (n x k)
        for i in range(self.samples):
            mean_rewards = np.random.beta(self.Beta[0], self.Beta[1])
            samples.append(mean_rewards)
        opt_guess = np.max(samples, axis = 1)
        update = np.exp2(-lam * np.array((opt_guess[:, np.newaxis] - samples) ** 2)) # (n x k)

        q_prior = np.zeros((self.samples, self.arms))
        q_prior.fill(1 / self.arms)
        
        for i in range(self.num_iterations):
            q_i = np.mean(q_prior, axis = 0)
            q_i_cond = q_i * update
            q_i_cond /= np.sum(q_i_cond)
            
            diff = np.max(np.abs(q_i_cond - q_prior))
            q_prior = q_i_cond
            if diff < self.max_diff:
                break
        return q_prior

    def update_beliefs(self, action, reward):
        if self.agent_type in ['simple', 'UCB']:
            self.select_counts[action] += 1
            self.Q[action] += (reward - self.Q[action]) / self.select_counts[action]
        elif self.agent_type in ['TS', 'gittins', 'BLASTS', 'adaBLASTS']:
            if reward == 1:
                self.Beta[0][action] += 1
            else:
                self.Beta[1][action] += 1
        return 0