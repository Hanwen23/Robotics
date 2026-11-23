"""Write the recorded per-epoch training loss as an English-language chart."""


def save_training_loss(history, destination, *, title):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    epochs = [entry["epoch"] for entry in history]
    losses = [entry["loss"] for entry in history]
    axes.plot(epochs, losses, marker="o", markersize=3)
    axes.set(title=title, xlabel="Epoch", ylabel="Mean Training Loss")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(axis="y", alpha=0.25)

    temporary = destination.with_suffix(".png.tmp")
    figure.savefig(temporary, format="png", dpi=160, backend="agg")
    temporary.replace(destination)
