from plotter import plotting_model

# run.py
new_model = plotting_model(location="1000_run_TS_criteria_multi_target_temperature_0.0001.npz", use_prior_BLASTS=True)
# run_plotter.py
# new_model = plotting_model(location="test_plotter.npz")
# run2.py
# new_model = plotting_model(location="test2.npz")

new_model.plot_multi_target(log2=False, start=0, end=100, cum=True, regular=False,
                            log_beta=False, softmax=False, selected=False, chosen=True)
# new_model.save_all_params("10_arm_5000_trials_0_1_temperature.npz")