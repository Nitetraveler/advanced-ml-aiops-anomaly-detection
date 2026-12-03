# Source in every new shell.
export LAB_HOME="$HOME/aiops-lab"
export MLFLOW_TRACKING_URI="http://localhost:5000"
export MPLBACKEND=Agg
export PYTHONPATH="$LAB_HOME/src"
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

source "$LAB_HOME/.venv/bin/activate"
cd "$LAB_HOME"
