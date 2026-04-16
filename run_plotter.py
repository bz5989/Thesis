from plotter import plotting_model

# run.py
new_model = plotting_model(location="TS_5_multi_target_start_0_temp_0.1.npz", use_prior_BLASTS=True)
# new_model = plotting_model(location="multi_target_len_10_temp_0.1.npz", use_prior_BLASTS=True)
# new_model = plotting_model(location="10_arm_info_variations.npz")
# new_model = plotting_model(location="test.npz", use_prior_BLASTS=True)
# run_plotter.py
# new_model = plotting_model(location="test_plotter.npz")
# run2.py
# new_model = plotting_model(location="test2.npz")

# new_model.plot_all(regular=False, log2=True)
# new_model.plot_which(start=0, end=10, regular=False, log2=True, which=[1, 2], all_multi=False, which_multi=[0,1,4,5,9,11,13,14,16])
# new_model.plot_which(start=0, end=100, regular=False, log2=True, which=[0,1,2,3,4,5,6,7,8,9,10,11,12])
# new_model.plot_all(plot_beta=True, regular=False)
new_model.plot_multi_target(regular=False, cum=False, selected=True)
# new_model.plot_multi_target(log2=False, start=0, end=100, cum=True, regular=False,
                            # log_beta=False, softmax=False, selected=False, chosen=True)

# new_model.save_all_params("10_arm_5000_trials_0_1_temperature.npz")