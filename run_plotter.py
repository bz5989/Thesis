from plotter import plotting_model

new_model = plotting_model(location="test.npz")

# new_model.print(a_star=True)
new_model.plot_all(log2=True, cum=True, ratio=False, plot_beta=False, plot_a_star=False)