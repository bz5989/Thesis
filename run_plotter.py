from plotter import plotting_model

new_model = plotting_model(location="10_arm_info_variations.npz")
# new_model = plotting_model(location="test.npz")

# new_model.print(a_star=True)
new_model.plot_which(which=[1, 2, 3, 4, 5, 6, 7, 8], all_multi=True, which_multi=[0, 2, 4, 6, 8], start=30, end=100, regular=False, log2=True, cum=False, ratio=False, plot_beta=False, plot_a_star=False)
# new_model.save_all_params("10_arm_info_variations.npz")