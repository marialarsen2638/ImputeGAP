
# ===============================================================================================================
# SOURCE: ImputeINR: Time Series Imputation via Implicit Neural Representations for Disease Diagnosis with
#         Missing Data (IJCAI 2025) - https://www.ijcai.org/proceedings/2025/1027
#         https://github.com/Leanna97/ImputeINR
#
# THIS CODE HAS BEEN MODIFIED TO ALIGN WITH THE REQUIREMENTS OF IMPUTEGAP
# WHILE STRIVING TO REMAIN AS FAITHFUL AS POSSIBLE TO THE ORIGINAL IMPLEMENTATION.
# ===============================================================================================================

import random
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import AgglomerativeClustering
from imputegap.tools import utils as utils_imp
from imputegap.wrapper.AlgoPython.ImputeINR.models import make

MASK_RATE = 0.125

def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def _adaptive_clustering(data):
    n_vars = data.shape[1]
    if n_vars < 2:
        return list(range(n_vars)), [n_vars]

    corr = pd.DataFrame(data).corr().fillna(0).values
    np.fill_diagonal(corr, 1.0)
    dist = np.nan_to_num(1 - corr)

    clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=1., metric='precomputed',
                                         linkage='complete')
    labels = clustering.fit_predict(dist)

    order, group_sizes = [], []
    for g in range(labels.max() + 1):
        idx = [i for i in range(n_vars) if labels[i] == g]
        order += idx
        group_sizes.append(len(idx))
    return order, group_sizes


def _model_spec(seq_len, n_vars, group_sizes, depth):
    tokenizer = {'name': 'timeseries_tokenizer',
                 'args': {'input_size': seq_len, 'patch_size': 1, 'padding': 0, 'img_channels': 2 * n_vars}}
    hyponet = {'name': 'ImputeINR_hypo',
               'args': {'group': 1, 'global_depth': 1, 'group_depth': 1, 'in_dim': 1, 'out_dim': n_vars,
                        'global_hidden_dim': 16, 'group_hidden_dim': 16, 'use_pe': True, 'pe_dim': 16,
                        'out_bias': 0, 'pe_sigma': 1024, 'fourier_coef': max(1, seq_len // 2),
                        'group_num_list': group_sizes}}
    encoder = {'name': 'transformer_encoder',
               'args': {'dim': 64, 'depth': depth, 'n_head': 4, 'head_dim': 64, 'ff_dim': 256, 'multiscale': True}}

    return {'name': 'ImputeINR',
            'args': {'tokenizer': tokenizer, 'hyponet': hyponet, 'n_groups': max(64, n_vars),
                     'transformer_encoder': encoder}}


def _predict(model, x, visible, coord):
    # x, visible: (B, seq_len, N)
    # the model gets the data (0 where not visible) stacked with the mask -> (B, 2N, seq_len)
    x = x.permute(0, 2, 1)
    m = visible.permute(0, 2, 1).float()
    hyponet = model({'inp': torch.cat([x * m, m], dim=1)})
    return hyponet(coord.expand(x.shape[0], -1, -1))


def recov_imputeinr(incomp_data, seq_len=96, epochs=100, batch_size=128, lr=1e-3, depth=6, seed=42, tr_ratio=0.7,
                    use_cuda=0, verbose=True):
    """
    ImputeINR imputation of a (timestamps, series) matrix.

    Parameters
    ----------
    incomp_data : numpy.ndarray
        Matrix with the missing values as NaN.
    seq_len : int
        Window length (96 in the paper), capped at the number of timestamps.
    epochs : int
        Training epochs.
    batch_size : int
        Windows per batch.
    lr : float
        Adam learning rate, divided by 10 for the last 20% of the epochs.
    depth : int
        Number of transformer blocks.
    seed : int
        Random seed.
    tr_ratio : float
        Fraction of the observed values used for training. The rest is split into validation (to pick
        the best epoch) and test, like the other ImputeGAP algorithms (0.7 -> 70/10/20).
        With 1 there is no validation and the last epoch is used.
    use_cuda : int
        1 to run on GPU (see utils.check_cuda), 0 for CPU.
    verbose : bool
        Print config and training progress.

    Returns
    -------
    numpy.ndarray
        Imputed matrix (observed values are not modified).
    """
    recov = np.copy(incomp_data)
    m_mask = np.isnan(incomp_data)

    if not 0 < tr_ratio <= 1:
        raise ValueError(f"tr_ratio must be in (0, 1], got {tr_ratio}")
    if not m_mask.any() or m_mask.all():
        return recov

    _set_seed(seed)
    device = torch.device('cuda' if use_cuda == 1 and torch.cuda.is_available() else 'cpu')

    data = np.asarray(incomp_data, dtype=np.float64)
    n_time, n_vars = data.shape
    seq_len = int(max(1, min(seq_len, n_time)))

    # normalize each series using only the observed values
    mean = np.nanmean(data, axis=0)
    std = np.nanstd(data, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
    norm = (data - mean) / std

    order, group_sizes = _adaptive_clustering(norm)
    norm = norm[:, order]
    obs_mask = ~m_mask[:, order]

    # split the observed values into train / val / test
    ts_r, val_r = utils_imp.sets_splitter_based_on_training(tr_ratio, verbose=False)
    rng = np.random.RandomState(seed)
    obs_idx = rng.permutation(np.flatnonzero(obs_mask))
    n_val = int(round(val_r * len(obs_idx)))
    n_test = int(round(ts_r * len(obs_idx)))

    val_mask = np.zeros(data.size, dtype=bool)
    val_mask[obs_idx[:n_val]] = True
    val_mask = val_mask.reshape(n_time, n_vars)
    test_mask = np.zeros(data.size, dtype=bool)
    test_mask[obs_idx[n_val:n_val + n_test]] = True
    test_mask = test_mask.reshape(n_time, n_vars)
    train_mask = obs_mask & ~val_mask & ~test_mask

    X = torch.tensor(np.nan_to_num(norm), dtype=torch.float32, device=device)
    obs_t = torch.tensor(obs_mask, device=device)
    train_t = torch.tensor(train_mask, device=device)
    val_t = torch.tensor(val_mask, device=device)
    test_t = torch.tensor(test_mask, device=device)

    ar = torch.arange(seq_len, device=device)

    # training: sliding windows with stride 1, skipping the ones without any training value
    cum = torch.cat([torch.zeros(1, device=device), train_t.any(1).float().cumsum(0)])
    train_starts = torch.arange(n_time - seq_len + 1, device=device)
    train_starts = train_starts[(cum[train_starts + seq_len] - cum[train_starts]) > 0]

    # inference: non-overlapping windows + one at the end if needed
    eval_starts = list(range(0, n_time - seq_len + 1, seq_len))
    if eval_starts[-1] + seq_len < n_time:
        eval_starts.append(n_time - seq_len)
    eval_starts = torch.tensor(eval_starts, device=device)

    model = make(_model_spec(seq_len, n_vars, group_sizes, depth)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    coord = torch.linspace(-1, 1, seq_len, device=device).view(1, seq_len, 1)

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"(IMPUTATION) ImputeINR\n\tMatrix: {n_time}, {n_vars}\n\tseq_len: {seq_len}\n\tepochs: {epochs}"
              f"\n\tbatch_size: {batch_size}\n\tlr: {lr}\n\tdepth: {depth}\n\tseed: {seed}\n\ttr_ratio: {tr_ratio}"
              f"\n\tts_ratio: {ts_r}\n\tval_ratio: {val_r}\n\tobserved values (train/val/test): "
              f"{int(train_mask.sum())}/{int(val_mask.sum())}/{int(test_mask.sum())}"
              f"\n\tmask_rate (internal): {MASK_RATE}\n\tgroups: {group_sizes}\n\ttraining windows: "
              f"{len(train_starts)}\n\tparams: {n_params}\n\tdevice: {device}\n")
        print(f"\ncall: imputeinr.impute(params={{'seq_len': {seq_len}, 'epochs': {epochs}, 'batch_size': {batch_size}, "
              f"'lr': {lr}, 'depth': {depth}, 'seed': {seed}}})\n\n")

    def impute_all(visible):
        # predict the full matrix, averaging where windows overlap
        model.eval()
        out = torch.zeros_like(X)
        count = torch.zeros(n_time, 1, device=device)
        with torch.no_grad():
            for b in range(0, len(eval_starts), batch_size):
                idx = eval_starts[b:b + batch_size, None] + ar
                pred = _predict(model, X[idx], visible[idx], coord)
                out.index_put_((idx.flatten(),), pred.reshape(-1, n_vars), accumulate=True)
                count.index_put_((idx.flatten(),), torch.ones(idx.numel(), 1, device=device), accumulate=True)
        return out / count

    best_val, best_state, best_epoch = None, None, epochs
    for epoch in range(1, epochs + 1):
        for g in optimizer.param_groups:
            g['lr'] = lr if epoch <= round(epochs * 0.8) else lr * 0.1

        model.train()
        perm = train_starts[torch.randperm(len(train_starts), device=device)]
        losses = []
        for b in range(0, len(perm), batch_size):
            idx = perm[b:b + batch_size, None] + ar
            # batchnorm in the multiscale block breaks with a single window
            if idx.shape[0] < 2 and len(perm) > 1:
                continue
            x, real = X[idx], train_t[idx]

            # hide part of the real values and train the model to reconstruct them
            hidden = torch.rand(real.shape, device=device) <= MASK_RATE
            target = hidden & real
            if not target.any():
                continue
            pred = _predict(model, x, real & ~hidden, coord)
            loss = ((pred - x)[target] ** 2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        msg = f"epoch {epoch}/{epochs}: train mse={np.mean(losses) if losses else float('nan'):.4f}"
        if val_mask.any():
            pred = impute_all(train_t)   # only train values visible here
            val_mse = ((pred - X)[val_t] ** 2).mean().item()
            msg += f", val mse={val_mse:.4f}"
            if best_val is None or val_mse < best_val:
                best_val, best_epoch = val_mse, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                msg += " (best)"
        if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
            print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)
    if verbose:
        print(f"\nbest epoch: {best_epoch}" + (f" (val mse={best_val:.4f})" if best_val is not None else ""))
        if test_mask.any():
            pred = impute_all(train_t)
            test_mse = ((pred - X)[test_t] ** 2).mean().item()
            print(f"test mse (normalized, {int(test_mask.sum())} held-out values): {test_mse:.4f}")

    # final imputation, now with all observed values visible (val and test included)
    pred = impute_all(obs_t).cpu().numpy()
    imputed = np.empty_like(pred)
    imputed[:, order] = pred
    imputed = imputed * std + mean

    recov[m_mask] = imputed[m_mask]
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return recov
