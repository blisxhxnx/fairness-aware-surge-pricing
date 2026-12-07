from data.download_data import download_all
from data.preprocess import preprocess
from models.train import train
from visualization.plots import make_plots


def run_pipeline() -> None:
    download_all()
    preprocess()
    train()
    make_plots()


if __name__ == "__main__":
    run_pipeline()
