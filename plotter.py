import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

class plotting_model:
    def __init__(self, location="model_data.npz", use_prior_BLASTS=False):
        """
        Initializes an environment for a bandit agent

        Args: 
            location (str): location of saved model data
        """
        plt.rcParams.update({"axes.prop_cycle": plt.cycler("color", plt.cm.tab20.colors)})
        self.get_all_params(location)
        if use_prior_BLASTS:
            self.use_priors = True
            self.calculate_simplified_priors()
        else:
            self.use_priors = False

    def calculate_simplified_priors(self):
        data = np.load("10_arm_1_10_100_1000_BLASTS.npz", allow_pickle=True)
        self.prior_regret = np.mean(data['regrets'], axis=1)
        self.prior_labels = data['labels']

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
        self.multi_labels = data['multi_labels']
        params = data['params']
        self.arms = int(params[0])
        self.gittins = bool(params[1])
        self.given = bool(params[2])
        self.where_gittins = int(params[3])
        self.num_steps = int(params[4])
        self.num_runs = int(params[5])
        self.stress = bool(params[6])
        self.delta = float(params[7])
        self.multiBLASTS = bool(params[8])
        self.adaBLASTS = bool(params[9])
        self.multiRewards = data['multi_rewards']
        self.multiRegrets = data['multi_regrets']
        self.multiOptimals = data['multi_optimals']
        if 'selected_targets' in data:
            self.selected_targets = data['selected_targets']
            self.chosen_targets = data['chosen_targets']
            self.rates = data['rates']
            self.log_betas = data['log_betas']
            self.softmax_entropies = data['softmax_entropies']
        else:
            self.selected_targets = None
            self.chosen_targets = None
            self.rates = None
            self.log_betas = None
            self.softmax_entropies = None

    def save_all_params(self, filename):
        params = np.array([self.arms, self.gittins, self.given, self.where_gittins, 
                           self.num_steps, self.num_runs, self.stress, self.delta, self.multiBLASTS, self.adaBLASTS])
        
        np.savez(filename, 
                rewards=self.all_rewards, regrets=self.all_regrets, optimals=self.all_optimals, 
                a_stars=self.all_a_stars, betas=self.all_betas, entropies=self.entropies,
                labels=self.labels, func_labels=self.func_labels, multi_labels=self.multi_labels, params=params,
                multi_rewards=self.multiRewards, multi_regrets=self.multiRegrets, multi_optimals=self.multiOptimals,
                selected_targets=self.selected_targets, chosen_targets=self.chosen_targets, rates=self.rates,
                log_betas=self.log_betas, softmax_entropies=self.softmax_entropies)

    def print(self, a_star=False):
        if a_star:
            print(self.all_a_stars)
    # plot all agents

    def plot_multi_target(self, start=0, end=100, regular=True, log2=False, cum=False, 
                          log_beta=False, softmax=False, selected=False, chosen=False):
        self.regular = regular
        self.log2 = log2
        self.cum = cum
        self.log_beta = log_beta
        self.softmax = softmax
        self.selected = selected
        self.chosen = chosen
        # set the font size
        plt.rcParams.update({'font.size': 10})

        count = 0
        if self.regular:
            count += 1
        if self.log2:
            count += 1
        if self.cum:
            count += 1
        if self.log_beta:
            count += 1
        if self.softmax:
            count += 1
        if self.selected:
            count += 1
        if self.chosen:
            count += 1
        print(self.labels)
        # print([(i, label) for i, label in enumerate(self.multi_labels)])
        # print(self.selected_targets.shape)
        # average_usage = [[np.mean(self.selected_targets[i,:,j]) for i in range(self.selected_targets.shape[0])] for j in range(self.selected_targets.shape[2])]
        # print(len(average_usage), len(average_usage[0]))
        # print(average_usage)
        # print(self.selected_targets[2,:,0])
        # print(self.rates[49,:,0])
        if count == 0:
            return
        if count == 1:
            fig, axs = plt.subplots(1, 1, figsize=(7, 5), squeeze=False)
        else:
            fig, axs = plt.subplots(count, 1, figsize=(7, 10), squeeze=False)
        axs = [ax[0] for ax in axs]
        for ax in axs:
            ax.set_xlim(left=start, right=end)
        g = -1
        if self.regular:
            g += 1
            axs[g].set_title(f"Episodic Regret for {self.arms} bandits")
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                axs[g].plot(np.mean(self.all_regrets[i], axis=0), label=label)
            if self.use_priors:
                for i, label in enumerate(self.prior_labels):
                    axs[g].plot(self.prior_regret[i], label=label + " Prior", linestyle='dashed')
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Average Regret")
            axs[g].legend(loc="best")
            # fig.legend(loc="outside right")

        if self.log2:
            g += 1
            axs[g].set_title(f"Log Episodic Regret for {self.arms} bandits")
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                axs[g].plot(np.log2(np.mean(self.all_regrets[i], axis=0)), label=label)
            if self.use_priors:
                for i, label in enumerate(self.prior_labels):
                    axs[g].plot(np.log2(self.prior_regret[i]), label=label, linestyle='dashed')
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Log Average Regret")
            axs[g].legend(loc="best")
            # fig.legend(loc="outside right")

        if self.cum:
            g += 1
            axs[g].set_title(f"% Cumulative Discounted Regret for {self.arms} bandits")
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                axs[g].plot(np.cumsum(np.mean(self.all_regrets[i], axis=0)), label=label)
            if self.use_priors:
                for i, label in enumerate(self.prior_labels):
                    axs[g].plot(np.cumsum(self.prior_regret[i]), label=label, linestyle='dashed')
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Cumulative Average Regret")
            fig.legend(loc="outside right")
    
        if self.log_beta:
            g += 1
            axs[g].set_title(f"Log Beta Count for {self.arms} bandits")
            axs[g].grid(True)
            # print(self.log_betas[0])
            axs[g].plot(np.mean(self.log_betas, axis=0))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Log Beta Count")
            # fig.legend(loc="outside right")

        if self.softmax:
            g += 1
            axs[g].set_title(f"Softmax Entropy for {self.arms} bandits")
            axs[g].grid(True)
            axs[g].plot(np.mean(self.softmax_entropies, axis=0))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Softmax Entropy")
            # fig.legend(loc="outside right")
        
        if self.selected:
            g += 1
            axs[g].set_title(f"Selected Targets for {self.arms} bandits")
            axs[g].grid(True)
            for i in range(self.selected_targets.shape[2]):
                # print(self.selected_targets[:,:,i])
                axs[g].plot(np.mean(self.selected_targets[:,:,i], axis=0), label="Target = {}".format(self.multi_labels[i]))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Selected Targets")
            fig.legend(loc="outside right")
        
        # print(self.chosen_targets.shape)
        if self.chosen:
            g += 1
            axs[g].set_title(f"Chosen Targets for {self.arms} bandits")
            axs[g].grid(True)
            axs[g].plot(self.chosen_targets[40])
            # axs[g].plot(np.mean(self.chosen_targets, axis=0))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Chosen Target")
            # fig.legend(loc="outside right")
        
        # if self.ts_counter:
            # print("to-do")
        
        plt.set_cmap('tab10')
        plt.show()

    def plot_which(self, which=[], all_multi=True, which_multi=[], start=0, end=100, regular=True, log2=False, cum=False, ratio=False, plot_beta=False, plot_a_star=False):
        self.regular = regular
        self.log2 = log2
        self.cum = cum
        self.ratio = ratio
        self.plot_beta = plot_beta
        self.plot_a_star = plot_a_star
        # if self.adaBLASTS == False:
            # self.plot_beta = False
            # self.plot_a_star = False
        self.which = which
        self.all_multi = all_multi
        self.which_multi = which_multi
        self.plot_which_within_range(start, end)

    def plot_all(self, start=0, end=100, regular=True, log2=False, cum=False, ratio=False, plot_beta=False, plot_a_star=False):
        """
            regular (Boolean): Turn on/off regular plot of regret
            log2 (Boolean): Turn on/off log_2 plot of regret
            cum (Boolean): Turn on/off plot of cumulative regret
            ratio (Boolean): Turn on/off plot of ratio of agents to gittins (requires gittins or given to be True)
            plot_beta (Boolean): Turn on/off plot of beta values (only valid when adaBLASTS and one beta_func)
            plot_a_star (Boolean): Turn on/off plot of a* values (only valid when adaBLASTS and one beta_func)
        """
        self.regular = regular
        self.log2 = log2
        self.cum = cum
        self.ratio = ratio
        self.plot_beta = plot_beta
        self.plot_a_star = plot_a_star
        # if self.adaBLASTS == False:
            # self.plot_beta = False
            # self.plot_a_star = False
        self.plot_all_within_range(start, end)

    def plot_which_within_range(self, start=0, end=100):
        # set the font size
        plt.rcParams.update({'font.size': 10})
        plt.rcParams['text.usetex'] = True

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
        if count == 1:
            fig, axs = plt.subplots(1, 1, figsize=(7, 5), squeeze=False)
        else:
            fig, axs = plt.subplots(count, 1, figsize=(7, 10), squeeze=False)
        axs = [ax[0] for ax in axs]
        for ax in axs:
            ax.set_xlim(left=start, right=end)
        g = -1
        if self.regular:
            g += 1
            axs[g].set_title(f"Episodic Regret for {self.arms} bandits")
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                if not i in self.which:
                    continue
                if label != "multiBLASTS":
                    axs[g].plot(np.mean(self.all_regrets[i], axis=0), label=label)
                else:
                    for j in range(self.multiRegrets.shape[0]):
                        if not self.all_multi and not j in self.which_multi:
                            continue
                        axs[g].plot(np.mean(self.multiRegrets[j], axis=0), label=label + " beta {}".format(self.multi_labels[j]))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Average Regret")
            axs[g].legend(loc="best")

        if self.log2:
            g += 1
            axs[g].set_title(f"Log Episodic Regret for {self.arms} bandits")
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                if not i in self.which:
                    continue
                if label != "multiBLASTS":
                    items = label.split(" ")
                    if items[0] == "adaBLASTS":
                        # partial = items[2].split("_t")
                        # if partial[0] == "sqrt":
                        #     label = r"$\beta = {} \cdot \sqrt t$".format(partial[1])
                        # elif partial[0] == "linear":
                        #     label = r"$\beta = {} \cdot t$".format(partial[1])
                        # elif partial[0] == "sq":
                        #     label = r"$\beta = {} \cdot t^2$".format(partial[1])
                        # elif partial[0] == "exp":
                        #     label = r"$\beta = {} \cdot e^{{t/10}}$".format(partial[1])
                        if items[2] == "base":
                            label = r"$\beta = \beta_\mathrm{info}()$"
                        elif items[2] == "sq":
                            label = r"$\beta = (\beta_\mathrm{info}())^2$"
                        elif items[2] == "sqrt":
                            label = r"$\beta = \sqrt{\beta_\mathrm{info}()}$"
                        elif items[2] == "exp":
                            label = r"$\beta = e^{\beta_\mathrm{info}()} - 1$"
                        elif items[2] == "neg_exp":
                            label = r"$\beta = e^{-\beta_\mathrm{info}()}$"
                        elif items[2] == "scaled_t":
                            label = r"$\beta = \beta_\mathrm{info}() \cdot t$"
                        elif items[2] == "scaled_tot2":
                            label = r"$\beta = \beta_\mathrm{info}() \cdot I_{tot}^2$"
                        elif items[2] == "scaled_tot":
                            label = r"$\beta = \beta_\mathrm{info}() \cdot I_{tot}$"
                    elif items[0] == "beta":
                        label = r"$\beta = {}$".format(items[2])
                    axs[g].plot(np.log2(np.mean(self.all_regrets[i], axis=0)), label=label)
                else:
                    for j in range(self.multiRegrets.shape[0]):
                        if not self.all_multi and not j in self.which_multi:
                            continue
                        axs[g].plot(np.log2(np.mean(self.multiRegrets[j], axis=0)), label=r"$\beta = {:.2e}$".format(self.multi_labels[j]))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Log Average Regret")
            axs[g].legend(loc="best")

        if self.cum:
            g += 1
            axs[g].set_title(f"% Cumulative Regret for {self.arms} bandits")
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                if not i in self.which:
                    continue
                if label != "multiBLASTS":
                    axs[g].plot(np.cumsum(np.mean(self.all_regrets[i], axis=0)), label=label)
                else:
                    for j in range(self.multiRegrets.shape[0]):
                        if not self.all_multi and not j in self.which_multi:
                            continue
                        axs[g].plot(np.cumsum(np.mean(self.multiRegrets[j], axis=0)), label=label + " beta {}".format(self.multi_labels[j]))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Cumulative Average Regret")

        # if self.ratio and (self.gittins or self.given):
        #     g += 1
        #     # plot the regret ratio relative to gittins in the bottom subplot
        #     axs[g].set_title(f"% Relative Regret for {self.arms} bandits")
        #     # axs[2].set_xlim(left=step)
        #     axs[g].grid(True)
        #     gittins = np.mean(self.all_regrets[self.where_gittins], axis=0)
        #     for i, label in enumerate(self.labels):
        #         if i != self.where_gittins and label != "multiBLASTS":
        #             axs[g].plot(np.mean(self.all_regrets[i], axis=0) / gittins, label=label)
        #         elif label == "multiBLASTS":
        #             for j in range(self.multiRegrets.shape[0]):
        #                 axs[g].plot(np.mean(self.multiRegrets[j], axis=0) / gittins, label=label + " beta {}".format(self.multi_labels[j]))
    
        #     axs[g].set_xlabel("Steps")
        #     axs[g].set_ylabel("Regret Ratio vs. Gittins")
        #     axs[g].legend(loc="best")

        # if self.plot_beta:
        # #     g += 1
        # #     axs[g].set_title(f"% Plot beta tracker for {self.arms} bandits")
        # #     axs[g].grid(True)
        # #     for i, label in enumerate(self.func_labels):
        # #         axs[g].plot(np.log(np.mean(self.all_betas[i], axis=0)), label=label)
        # #     axs[g].set_xlabel("Steps")
        # #     axs[g].set_ylabel("Log Beta")
        # #     axs[g].legend(loc="best")
        #     g+=1
        
        # if self.plot_a_star:
        #     g += 1
        #     axs[g].set_title(f"% Plot a* tracker for {self.arms} bandits")
        #     axs[g].grid(True)
        #     for i, label in enumerate(self.func_labels):
        #         axs[g].plot(np.mean(self.all_a_stars[i], axis=0), label=label)
        #     if self.gittins or self.given:
        #         entropies = self.entropies
        #         axs[g].plot(np.mean(entropies, axis=0), label="Gittins")
        #     axs[g].set_xlabel("Steps")
        #     axs[g].set_ylabel("Difference in Entropies")
        #     axs[g].legend(loc="best")

        # use a color map to distinguish between the lines in the plot
        plt.set_cmap('tab10')

        plt.show()

    def plot_all_within_range(self, start=0, end=100):
        # set the font size
        plt.rcParams.update({'font.size': 10})
        # print(self.adaBLASTS)
        # print(self.plot_beta)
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
        if count == 1:
            fig, axs = plt.subplots(1, 1, figsize=(7, 5), squeeze=False)
        else:
            fig, axs = plt.subplots(count, 1, figsize=(7, 10), squeeze=False)
        # print(axs)
        axs = [ax[0] for ax in axs]
        for ax in axs:
            ax.set_xlim(left=start, right=end)

        g = -1
        if self.regular:
            g += 1
            axs[g].set_title(f"Episodic Regret for {self.arms} bandits")
            # axs[g].set_xlim(left=step)
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                if label != "multiBLASTS":
                    axs[g].plot(np.mean(self.all_regrets[i], axis=0), label=label)
                else:
                    # print(self.multiRegrets.shape)
                    for j in range(self.multiRegrets.shape[0]):
                        axs[g].plot(np.mean(self.multiRegrets[j], axis=0), label=label + " beta {}".format(self.multi_labels[j]))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Average Regret")
            axs[g].legend(loc="best")

        if self.log2:
            g += 1
            axs[g].set_title(f"Log Episodic Regret for {self.arms} bandits")
            # axs[g].set_xlim(left=step)
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                if label != "multiBLASTS":
                    axs[g].plot(np.log2(np.mean(self.all_regrets[i], axis=0)), label=label)
                else:
                    for j in range(self.multiRegrets.shape[0]):
                        axs[g].plot(np.log2(np.mean(self.multiRegrets[j], axis=0)), label=label + " beta {}".format(self.multi_labels[j]))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Log Average Regret")
            axs[g].legend(loc="best")

        if self.cum:
            g += 1
            axs[g].set_title(f"% Cumulative Regret for {self.arms} bandits")
            # axs[g].set_xlim(left=step)
            axs[g].grid(True)
            for i, label in enumerate(self.labels):
                if label != "multiBLASTS":
                    axs[g].plot(np.cumsum(np.mean(self.all_regrets[i], axis=0)), label=label)
                else:
                    for j in range(self.multiRegrets.shape[0]):
                        axs[g].plot(np.cumsum(np.mean(self.multiRegrets[j], axis=0)), label=label + " beta {}".format(self.multi_labels[j]))
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Cumulative Average Regret")
            # axs[g].legend(loc="best")

        if self.ratio and (self.gittins or self.given):
            g += 1
            # plot the regret ratio relative to gittins in the bottom subplot
            axs[g].set_title(f"% Relative Regret for {self.arms} bandits")
            # axs[2].set_xlim(left=step)
            axs[g].grid(True)
            gittins = np.mean(self.all_regrets[self.where_gittins], axis=0)
            for i, label in enumerate(self.labels):
                if i != self.where_gittins and label != "multiBLASTS":
                    axs[g].plot(np.mean(self.all_regrets[i], axis=0) / gittins, label=label)
                elif label == "multiBLASTS":
                    for j in range(self.multiRegrets.shape[0]):
                        axs[g].plot(np.mean(self.multiRegrets[j], axis=0) / gittins, label=label + " beta {}".format(self.multi_labels[j]))
    
            axs[g].set_xlabel("Steps")
            axs[g].set_ylabel("Regret Ratio vs. Gittins")
            axs[g].legend(loc="best")

        if self.plot_beta:
            g += 1
            axs[g].set_title(f"Beta tracker for {self.arms} bandits")
            axs[g].grid(True)

            invert_all_a_stars = 1 / (self.all_a_stars + 1e-6)
            # print(self.all_betas)
            # print(self.all_betas[0])
            for i, label in enumerate(self.func_labels):
                if label != "multiBLASTS":
                    items = label.split(" ")
                    if items[0] == "adaBLASTS":
                        # partial = items[2].split("_t")
                        # if partial[0] == "sqrt":
                        #     label = r"$\beta = {} \cdot \sqrt t$".format(partial[1])
                        # elif partial[0] == "linear":
                        #     label = r"$\beta = {} \cdot t$".format(partial[1])
                        # elif partial[0] == "sq":
                        #     label = r"$\beta = {} \cdot t^2$".format(partial[1])
                        # elif partial[0] == "exp":
                        #     label = r"$\beta = {} \cdot e^{{t/10}}$".format(partial[1])
                        if items[2] == "base":
                            label = r"$\beta = \beta_\mathrm{info}()$"
                        elif items[2] == "sq":
                            label = r"$\beta = (\beta_\mathrm{info}())^2$"
                        elif items[2] == "sqrt":
                            label = r"$\beta = \sqrt{\beta_\mathrm{info}()}$"
                        elif items[2] == "exp":
                            label = r"$\beta = e^{\beta_\mathrm{info}()} - 1$"
                        elif items[2] == "neg_exp":
                            label = r"$\beta = e^{-\beta_\mathrm{info}()}$"
                # axs[g].plot(np.log(np.mean(self.all_betas[i], axis=0)), label=label)
                # axs[g].plot(np.mean(invert_all_a_stars[i], axis=0), label="1 / a*")
                # mean beta value
                # axs[g].plot(np.mean(self.all_betas[i], axis=0), label=label)
                # single instance beta value
                axs[g].plot(self.all_betas[i][79], label=label)
                # axs[g].plot(self.all_betas[i][31], label=label)
                # axs[g].plot(np.mean(np.log(self.all_betas[i]), axis=0), label="log")
                # axs[g].plot(np.mean(np.sqrt(self.all_betas[i]), axis=0), label="sqrt")
                # axs[g].fill_between(x = range(0, 100), y1=np.log2(np.mean(self.all_betas[i], axis=0) - np.std(self.all_betas[i], axis=0)), y2=np.log2(np.mean(self.all_betas[i], axis=0) + np.std(self.all_betas[i], axis=0)), label=label)
            # axs[g].plot(np.mean(self.all_betas, axis=0))
            axs[g].set_xlabel("Steps")
            # axs[g].set_ylabel("Log Beta")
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