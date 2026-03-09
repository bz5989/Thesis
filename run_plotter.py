from plotter import plotting_model

new_model = plotting_model(location="test.npz")

new_model.plot_multi_target(log2=True, start=0, end=100, cum=True, regular=False, log_beta=False, softmax=False, selected=True)
# new_model.save_all_params("10_arm_info_variations.npz")