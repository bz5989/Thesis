import numpy as np
import math
from scipy.stats import beta, entropy
import jax
# import time
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def blahut_arimoto(distortion, beta, source=None, max_iters=1e4, tolerance=1e-5):
    """
    Blahut-Arimoto algorithm implementation in JAX.

    Args:
        distortion (jax.Array): The distortion matrix of shape (num_samples, num_actions).
        beta (float): The rate-distortion trade-off parameter.
        source (jax.Array, optional): The source distribution p(x). Defaults to uniform.
        max_iters (int): Maximum number of iterations to prevent infinite loops.
        tolerance (float): Tolerance for the change in distortion to determine convergence.

    Returns:
        jax.Array: The optimized conditional probability distribution q(y|x).
    """
    num_samples, num_actions = distortion.shape
    if source is None:
        source = jnp.ones((num_samples,)) / num_samples
    # print(distortion.shape)
    exp_dist = jnp.exp2(-beta * distortion)
    channel = jnp.ones_like(distortion) / num_actions
    D, prev_D = jnp.inf, 0.0
    iters = 0
    init_val = (channel, D, prev_D, iters)

    def body_fun(val):
        channel, D, prev_D, iters = val
        prev_D = D
        # print(source)
        channel_marginal = jnp.matmul(source[jnp.newaxis, :], channel).squeeze()
        channel = channel_marginal * exp_dist
        channel /= jnp.sum(channel, axis=1, keepdims=True)
        D = jnp.sum(source[:, jnp.newaxis] * channel * distortion)
        iters += 1
        return channel, D, prev_D, iters

    def cond_fun(val):
        channel, D, prev_D, iters = val
        return (jnp.abs(D - prev_D) > tolerance) & (iters < max_iters)
    final_channel, D_final, _, _ = jax.lax.while_loop(cond_fun, body_fun, init_val)
    return final_channel

# 3. Vectorize the computation using jax.vmap
# vmap tells JAX to run the function for each beta in the `betas` array.
# in_axes=(None, 0, None) maps the arguments:
#  - distortion -> None (use the same matrix for all calls)
#  - beta -> 0 (iterate over the first axis of the betas array)
#  - source -> None (use the same source for all calls)
vectorized_blahut_arimoto = jax.jit(jax.vmap(blahut_arimoto, in_axes=(0, 0, None)))
multi_target_blahut_arimoto = jax.jit(jax.vmap(blahut_arimoto, in_axes=(None, 0, None)))
blahut_arimoto = jax.jit(blahut_arimoto)

class Agent:
    def __init__(self, n):
        self.arms = n
        self.multi = False

    def reset(self):
        pass

    def select_action(self):
        pass

    def update_beliefs(self):
        pass
    
# Based on Q (estimated current reward)
class SimpleAgent(Agent):
    def __init__(self, n, **extras):
        super().__init__(n)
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

# Classic extension to include confidence bound based on times selected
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
        UCB.fill(2 * math.sqrt(math.log(self.time_step)))
        for i in range(self.arms):
            if self.select_counts[i] > 0:
                UCB[i] /= math.sqrt(self.select_counts[i])
            else:
                UCB[i] = 1_000
            UCB[i] += self.Q[i]
        self.time_step += 1
        return np.argmax(UCB)

# Based on Beta distribution
class TSAgent(Agent):
    def __init__(self, n):
        super().__init__(n)
        self.agent_type = 'ts'
        self.Beta = np.ones((2, n))
        # self.Beta.fill(.1)
    def reset(self):
        self.Beta = np.ones((2, self.arms))
        # self.Beta.fill(.1)
    def select_action(self):
        mean_rewards = np.random.beta(self.Beta[0], self.Beta[1])
        return np.argmax(mean_rewards)
    def update_beliefs(self, action, reward):
        if reward == 1:
            self.Beta[0][action] += 1
        else:
            self.Beta[1][action] += 1

# Based on pre-calculated Gittins indices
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
                ent = beta.entropy([int(self.Beta[0][i])], [int(self.Beta[1][i])])
        self.entropy = ent
        return index

# Based on Blahut-Arimoto algorithm with a given beta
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
            self.samples = 500
        self.inf_samples = 5000
        if 'beta' in extras:
            self.beta = extras['beta']
    def select_action(self):
        q_end = self.BLA(self.beta)
        choice = int(self.samples * np.random.rand())
        q_choice = q_end[choice].astype('float64')
        q_choice /= q_choice.sum()
        # print(q_choice, np.sum(q_choice))
        action = np.random.choice(self.arms, p=q_choice)
        return action
    def BLA(self, lam, inf_samples=None):
        if inf_samples is not None:
            num_samples = self.inf_samples
        else:
            num_samples = self.samples
        samples = [] # (n x k)
        for i in range(num_samples):
            mean_rewards = np.random.beta(self.Beta[0], self.Beta[1]).tolist()
            samples.append(mean_rewards)
        opt_guess = np.max(samples, axis = 1)
        distortion = jnp.array((opt_guess[:, np.newaxis] - samples) ** 2)
        q_final = blahut_arimoto(distortion, lam, None)
        # distortion = np.array((opt_guess[:, np.newaxis] - samples) ** 2)
        # update = np.exp2(-lam * distortion) # (n x k)

        # q_prior = np.zeros((self.samples, self.arms))
        # q_prior.fill(1 / self.arms)
        
        # for i in range(self.num_iterations):
        #     q_i = np.mean(q_prior, axis = 0)
        #     q_i_cond = q_i * update
        #     q_i_cond /= np.sum(q_i_cond, axis=1, keepdims=True)
        #     # print(np.shape(q_i_cond))
        #     # print(q_i_cond)
            
        #     diff = np.max(np.abs(q_i_cond - q_prior))
        #     q_prior = q_i_cond
        #     if diff < self.max_diff:
        #         break
        # q_final = q_prior
        return q_final
    
class multiBLASTSAgent(Agent):
    def __init__(self, n, **extras):
        super().__init__(n)
        self.agent_type = 'multiBLASTS'
        self.multi = True
        self.betas = extras['betas']
        self.beta_counts = len(self.betas)
        self.Beta = np.ones((self.beta_counts, 2, self.arms))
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
            self.samples = 500
        self.inf_samples = 5000
    def select_actions(self):
        q_ends = self.BLA(self.betas)
        actions = []
        for i in range(self.beta_counts):
            choice = int(self.samples * np.random.rand())
            q_choice = q_ends[i][choice].astype('float64')
            q_choice /= q_choice.sum()
            action = np.random.choice(self.arms, p=q_choice)
            actions.append(action)
        return actions
    def BLA(self, lamdas, inf_samples=None):
        if inf_samples is not None:
            num_samples = self.inf_samples
        else:
            num_samples = self.samples
        distortions = []
        for i in range(self.beta_counts):
            samples = [] # (n x k)
            for j in range(num_samples):
                mean_rewards = np.random.beta(self.Beta[i][0], self.Beta[i][1]).tolist()
                samples.append(mean_rewards)
            opt_guess = np.max(samples, axis = 1)
            distortion = jnp.array((opt_guess[:, np.newaxis] - samples) ** 2)
            distortions.append(distortion)
        distortions = jnp.array(distortions)
        lamdas = jnp.array(lamdas)
        # print("Distortions", distortions.shape)
        # print("Lamdas", lamdas.shape)
        q_finals = vectorized_blahut_arimoto(distortions, lamdas, None)
        return q_finals
    def reset(self):
        self.Beta = np.ones((self.beta_counts, 2, self.arms))
        # self.Beta.fill(.1)
    def update_beliefs(self, actions, rewards):
        for i in range(self.beta_counts):
            if rewards[i] == 1:
                self.Beta[i][0][actions[i]] += 1
            else:
                self.Beta[i][1][actions[i]] += 1

class multiTargetBLASTSAgent(TSAgent):
    def __init__(self, n, **extras):
        super().__init__(n)
        self.agent_type = 'multiTargetBLASTS'
        self.multi = False

        self.TS_counter = 0
        self.valid_positions = jnp.array([0])
        self.softmax_entropy = 0
        # print(extras['cutoff'])
        self.num_iterations = 10000
        self.max_diff = 1e-5
        self.samples = 32
        self.orig_cutoff = 0.001
        self.cutoff = 0.001
        self.partial = False
        self.temperature = 1.0
        # for partial search
        # self.lower_bound = 0
        # self.upper_bound = len(self.betas)
        self.inf_samples = 128
        self.inf_beta = 1e9
        self.TS_limit = 5

        if 'betas' in extras:
            self.betas = extras['betas']
        elif 'beta_len' in extras:
            beta_len = extras['beta_len']
            k = self.find_starting_beta()
            self.betas = np.logspace(k, k + beta_len / 3, beta_len)


        if 'num_iterations' in extras:
            self.num_iterations = extras['num_iterations']
        if 'max_diff' in extras:
            self.max_diff = extras['max_diff']
        if 'samples' in extras:
            self.samples = extras['samples']
        # find a limiting cutoff
        if 'cutoff' in extras:
            self.orig_cutoff = extras['cutoff']
            self.cutoff = self.orig_cutoff
        if 'partial' in extras:
            self.partial = extras['partial']
        # reducing focuses on a single max, increasing spreads it out
        if 'temperature' in extras:
            self.temperature = extras['temperature']
        if 'range' in extras:
            self.lower_bound = extras['range'][0]
            self.upper_bound = extras['range'][1]
        if 'ts_limit' in extras:
            self.TS_limit = extras['ts_limit']

    def find_starting_beta(self):
        min_valid = 1e5
        for _ in range(3):
            betas = np.logspace(-5, 5, 21)
            q_end_projected = self.BLA(betas, inf_samples=self.inf_samples)
            rate = jnp.array([entropy(jnp.average(q_end_projected[i], axis=0)) - jnp.mean(entropy(q_end_projected[i], axis=1)) for i in range(len(betas))])
            valid_position = jnp.where(rate > self.cutoff)
            # print(valid_position)
            min_valid = min(min_valid, betas[valid_position][0])
        print(min_valid)
        return min_valid

    def BLA(self, lambdas, inf_samples=None):
        if inf_samples is not None:
            num_samples = inf_samples
        else:
            num_samples = self.samples
        num_samples = self.samples
        samples = [] # (n x k)
        for _ in range(num_samples):
            mean_rewards = np.random.beta(self.Beta[0], self.Beta[1]).tolist()
            samples.append(mean_rewards)
        opt_guess = np.max(samples, axis = 1)
        distortion = jnp.array((opt_guess[:, np.newaxis] - samples) ** 2)
        q_finals = multi_target_blahut_arimoto(distortion, lambdas, None)
        return q_finals
    
    def reset(self):
        self.Beta = np.ones((2, self.arms))
        self.cutoff = self.orig_cutoff
        self.TS_counter = 0

    def select_action(self):
        # if self.TS_counter > self.TS_limit:
            # return self.select_action_TS()
        if self.partial:
            return self.select_action_partial()
        else:
            return self.select_action_full()
    # big range and set next viable targets
    # find near-zero threshold beta target (maybe binary search)
    # check with everything below as well
    # negate and boltzmann (add temperature) softmax over the range for beta choice distribution

    def select_action_TS(self):
        mean_rewards = np.random.beta(self.Beta[0], self.Beta[1])
        return np.argmax(mean_rewards)

    def select_action_full(self):
        # projected remaining information
        q_end_projected = self.BLA(self.betas, inf_samples=self.inf_samples)
        # q_end_a_star = self.BLA([self.inf_beta], inf_samples=self.inf_samples)
        self.rate = jnp.array([entropy(jnp.average(q_end_projected[i], axis=0)) - jnp.mean(entropy(q_end_projected[i], axis=1)) for i in range(len(self.betas))])
        
        # remove threshold complete targets
        self.valid_positions = jnp.where(self.rate > self.cutoff, True, False)
        items = self.rate[self.valid_positions]
        new_lim = self.cutoff

        # q_end = self.BLA(self.lam, self.inf_samples)
        # q_ave = np.average(q_end, axis=0)
        # a_star = entropy(q_ave) - np.mean(entropy(q_end, axis=1))

        # store when this triggers
        if (len(items) == 0):
            self.TS_counter += 1
        elif self.TS_counter > 0:
            self.TS_counter -= 1
        
        while (len(items) == 0):
            new_lim *= 0.8
            self.valid_positions = jnp.where(self.rate > new_lim, True, False)
            items = self.rate[self.valid_positions]
        curr = jnp.array(items)
        # check removing this following line
        # self.cutoff *= 1.05
        
        # print(new_lim)

        # print(self.valid_positions)
        # print(items)

        # take the boltzmann softmax over the negative of the current information
        # curr_no_temp = curr
        curr /= self.temperature
        softmax = jax.nn.softmax(-curr)
        self.softmax_values = softmax
        # print(self.valid_positions)
        # print("Softmax: ", softmax)
        # no_temp_softmax = jax.nn.softmax(-curr_no_temp)
        # print('no temp version')
        # print("Softmax w.o. temp: ", no_temp_softmax)
        self.softmax_entropy = entropy(softmax)

        # store entropy of softmax for plot
        # store log(number of betas) above threshold for plot
        # store array of betas that are valid for plot (done)

        # pick a distribution based on the softmax, then sample from it
        distribution_rv = np.random.choice(len(curr), p=softmax)
        self.target = self.betas[self.valid_positions][distribution_rv]
        self.chosen_target = self.target
        q_end_curr = self.BLA(jnp.expand_dims(self.target, 0))

        instance_rv = int(self.samples * np.random.rand())
        q_choice = q_end_curr[instance_rv].astype('float64')[0]
        q_choice /= q_choice.sum()

        # print(q_end_curr)
        # print(q_choice)

        action = np.random.choice(self.arms, p=q_choice)
        return action
    
    # ignore for now
    def select_action_partial(self):
        subset = self.betas[self.lower_bound:self.upper_bound]
        q_end_curr = self.BLA(subset, inf_samples=self.inf_samples)
        # projected remaining information
        q_end_projected = self.BLA(subset, inf_samples=self.inf_samples)
        intermediate = [entropy(np.average(q_end_projected[i], axis=0)) - np.mean(entropy(q_end_projected[i], axis=1)) for i in range(len(self.betas))]
        
        # remove threshold complete targets
        items = []
        positions = []
        new_lim = self.cutoff
        while (len(items) == 0):
            for pos, i in enumerate(intermediate):
                if i > new_lim:
                    items.append(i)
                    positions.append(pos)
            if len(items) == 0:
                new_lim *= 0.8
        curr = jnp.array(items)
        self.cutoff *= 0.99

        # take the boltzmann softmax over the negative of the current information
        curr /= self.temperature
        softmax = jax.nn.softmax(-curr)

        # pick a distribution based on the softmax, then sample from it
        distribution_rv = np.random.choice(len(curr), p=softmax)
        self.selected_target = self.betas[positions[distribution_rv] + self.lower_bound]
        instance_rv = int(self.samples * np.random.rand())
        q_choice = q_end_curr[distribution_rv][instance_rv].astype('float64')
        q_choice /= q_choice.sum()

        # update subset

        action = np.random.choice(self.arms, p=q_choice)
        return action

# Variation of BLASTS that varies beta using a given function
class adaBLASTSAgent(BLASTSAgent):
    # extras = (num_steps, max_diff, samples, beta_function)
    def __init__(self, n, **extras):
        super().__init__(n)
        self.agent_type = 'adaBLASTS'
        self.lam = 1e9
        self.beta_func = extras['beta_func']
        self.mult = 1
        self.time_step = 1
        self.a_star = 0
        self.beta = self.beta_func(self)
        # print(self.total)
    def reset(self):
        self.Beta = np.ones((2, self.arms))
        self.time_step = 1
        self.a_star = 0
        self.beta = self.beta_func(self)
    def select_action(self):
        self.beta = self.beta_func(self)
        self.time_step += 1
        return super().select_action()


#RDTS Attempt
from cba import cba_rd_algo1, CBAParams
class RDTSAgent(TSAgent):
    def __init__(self, n, **extras):
        super().__init__(n)
        self.agent_type = 'rdts'
        self.lam0 = 1.0
        self.r = None
        self.num_samples = 100
        if 'distortion' in extras:
            self.distortion = extras['distortion']

    def get_distortion(self, inf_samples=None):
        if inf_samples is not None:
            num_samples = self.inf_samples
        else:
            num_samples = self.num_samples
        samples = [] # (n x k)
        for i in range(num_samples):
            mean_rewards = np.random.beta(self.Beta[0], self.Beta[1]).tolist()
            samples.append(mean_rewards)
        opt_guess = np.max(samples, axis = 1)
        distortion = jnp.array((opt_guess[:, np.newaxis] - samples) ** 2)
        return distortion

    # needs to be changed/figured out
    def distortion_distribution(self):
        p = jnp.ones((self.num_samples,)) / self.num_samples
        d = self.get_distortion()
        params = CBAParams(outer_iters=100, newton_iters=20, use_bits=True)
        _, _, r, w, lam_hist = cba_rd_algo1(p, d, D_target=float(self.distortion), params=params, r0=self.r, lam0=self.lam0)
        self.lam0 = float(lam_hist[-1])
        self.r = r
        # print("R", R)
        # print("D", D)
        # print("w", w)
        return w[0] / w[0].sum()

    def select_action(self):
        target_dist = self.distortion_distribution()
        action = np.random.choice(self.arms, p=target_dist)
        return action