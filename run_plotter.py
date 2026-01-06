from plotter import plotting_model

new_model = plotting_model(location="test.npz")

new_model.plot_all(log2=True, cum=False, ratio=False, plot_beta=True, plot_a_star=True)