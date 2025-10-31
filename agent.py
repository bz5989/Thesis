import numpy as np
import math

class Agent:
    def __init__(self, n):
        self.arms = n

    def reset(self):
        pass

    def select_action(self):
        pass

    def update_beliefs(self):
        pass
    
class SimpleAgent(Agent):
    def __init__(self, n, **extras):
        super().__init__(self, n)
        self.agent_type = 'simple'
        self.Q = np.zeros(n)
        self.select_counts = np.zeros(n)
        if 'epsilon' in extras:
            self.epsilon = extras['epsilon']
    def reset(self):
        self.Q = np.zeros(self.arms)
        self.select_counts = np.zeros(self.arms)
    def select_action(self):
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
    def update_beliefs(self, action, reward):
        self.select_counts[action] += 1
        self.Q[action] += (reward - self.Q[action]) / self.select_counts[action]

class UCBAgent(SimpleAgent):
    def __init__(self, n):
        super().__init__(n)
        self.agent_type = 'ucb'
        self.time_step = 0
    def reset(self):
        super().reset()
        self.time_step = 0
    def select_action(self):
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

class TSAgent(Agent):
    def __init__(self, n):
        super().__init__(n)
        self.agent_type = 'ts'
        self.Beta = np.ones((2, n))
    def reset(self):
        self.Beta = np.ones((2, self.arms))
    def select_action(self):
        mean_rewards = np.random.beta(self.Beta[0], self.Beta[1])
        return np.argmax(mean_rewards)
    def update_beliefs(self, action, reward):
        if reward == 1:
            self.Beta[0][action] += 1
        else:
            self.Beta[1][action] += 1

class GittinsAgent(TSAgent):
    def __init__(self, n, **extras):
        super().__init__(n)
        self.agent_type = 'gittins'
        self.gittins_indices = extras['gittins_indices']
    def select_action(self):
        index = 0
        likelihood = 0
        for i in range(self.arms):
            # curr = self.gittins_indices[(self.Beta[0][i], self.Beta[1][i])]
            curr = self.gittins_indices[int(self.Beta[0][i]), int(self.Beta[1][i])]
            if curr > likelihood:
                index = i
                likelihood = curr
        return index

class BLASTSAgent(TSAgent):
    def __init__(self, n, **extras):
        super().__init__(n)
        self.agent_type = 'BLASTS'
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
        if 'beta' in extras:
            self.beta = extras['beta']
    def select_action(self):
        q_end = self.BLA(self.beta)
        choice = int(self.samples * np.random.rand())
        q_choice = q_end[choice]
        if not np.isclose(1, np.sum(q_choice)):
            q_choice /= np.sum(q_choice)
        action = np.random.choice(self.arms, p=q_choice)
        return action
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

class adaBLASTSAgent(BLASTSAgent):
    # extras (varies):
    # if simple: extras = epsilon
    # if gittins: extras = gittins_indices array
    # if BLASTS: extras = (num_steps, max_diff, samples, beta)
    # if adaBLASTS: extras = (num_steps, max_diff, samples, beta_function)
    def __init__(self, n, **extras):
        super().__init__(n)
        self.agent_type = 'adaBLASTS'
        self.lam = 1e9
        self.beta_func = extras['beta_func']
        self.time_step = 1
        self.beta = self.beta_func(self)
    def reset(self):
        self.Beta = np.ones((2, self.arms))
        self.time_step = 1
    def select_action(self):
        self.beta = self.beta_func(self)
        self.time_step += 1
        return super().select_action()