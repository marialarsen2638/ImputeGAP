import numpy as np
import time

from imputegap.tools import utils # access into imputegap utilities

# create a directory for your algorithm and a recov python file with its logic
from imputegap.wrapper.AlgoPython.MeanImpute.recovImputeINR import recov_imputeinr

def imputeinr(incomp_data, seq_len=96, epochs=100, batch_size=128, lr=0.001, depth=6, seed=42, tr_ratio=0.7, logs=True, use_cuda=0, verbose=True):
    """
    Perform imputation using ImputeINR (time series imputation via implicit neural representations).

    A transformer reads each incomplete window (data + mask) and predicts the weights of a continuous function of time
    f(t) = trend + seasonal + group-wise residual, which is evaluated at every timestamp to fill the missing values.

    Parameters
    ----------
    incomp_data : numpy.ndarray
        The input time series with contamination (missing values represented as NaNs).

    seq_len : int, optional
        Window length; reduced to the number of timestamps if larger (default: 96).

    epochs : int, optional
        Number of epochs for training the model (default: 100).

    batch_size : int, optional
        Number of windows per batch (default: 128).

    lr : float, optional
        Learning rate of Adam, divided by 10 after 80% of the epochs (default: 0.001).

    depth : int, optional
        Number of transformer blocks (default: 6).

    seed : int, optional
        Random seed for reproducibility (default: 42).

    tr_ratio : float, optional
        Share of the observed values used for training; the rest is split into validation (keeps the best epoch) and test like the other ImputeGAP algorithms, e.g. 0.7 -> 70/10/20 (default: 0.7).

    logs : bool, optional
        Whether to print/log execution time and key events (default: True).

    use_cuda: int, optional, default 0
        CUDA usage mode: - 0: Force CPU. - 1: Use CUDA if available, otherwise fall back to CPU. - 2: Automatically detect CUDA availability.

    verbose : bool, optional
        Whether to print detailed output information during execution (default: True).


    Returns
    -------
    numpy.ndarray
        The imputed matrix with missing values filled in.

    Example
    -------
        >>> recov_data = imputeinr(incomp_data, seq_len=96, epochs=100)
        >>> print(recov_data.shape)

    References
    ----------
    Mengxuan Li, Ke Liu, Jialong Guo, Jiajun Bu, Hongwei Wang, Haishuai Wang: "ImputeINR: Time Series Imputation via Implicit Neural Representations for Disease Diagnosis with Missing Data", IJCAI'25
    https://www.ijcai.org/proceedings/2025/1027
    """
    
    use_cuda = utils.check_cuda(use_cuda=use_cuda, verbose=verbose)  # optional, handle cuda inside the library

    start_time = time.time()  # Record start time

    # core of the algorithm (multiple files stored into ./wrapper/AlgoPython/ImputeINR) ===============================
    recov_data = recov_imputeinr(incomp_data=incomp_data, seq_len=seq_len, epochs=epochs, batch_size=batch_size, lr=lr, depth=depth, seed=seed, tr_ratio=tr_ratio, use_cuda=use_cuda, verbose=verbose)

    end_time = time.time()
    
    if logs and verbose:
        print(f"\n> logs: imputation imputeinr - Execution Time: {(end_time - start_time):.4f} seconds\n")

    return recov_data