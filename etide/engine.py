"""Training and evaluation loops."""

import sys

import torch
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch, logger,
                    log_interval=2000):
    """One pass over `loader`; the LR scheduler is stepped after every optimizer step.

    Returns the sample-weighted mean of (total, base, ddr).
    """
    model.train()
    sums = torch.zeros(3, device=device)
    n_seen = 0
    show_bar = sys.stderr.isatty()
    it = tqdm(loader, desc=f"epoch {epoch}", dynamic_ncols=True, disable=not show_bar)

    for step, (x, y) in enumerate(it, 1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        output = model(x)
        loss, parts = criterion(output, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        bs = x.shape[0]
        sums += torch.stack([loss.detach(), parts["base"], parts["ddr"]]) * bs
        n_seen += bs

        if step % 100 == 0 or step == len(loader):
            avg = (sums / n_seen).tolist()
            if show_bar:
                it.set_postfix(loss=f"{avg[0]:.5f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
            elif step % log_interval == 0:
                logger.info(f"epoch {epoch} step {step}/{len(loader)} | loss {avg[0]:.7f} "
                            f"| lr {scheduler.get_last_lr()[0]:.7f}")

    total, base, ddr = (sums / max(n_seen, 1)).tolist()
    return {"loss": total, "base": base, "ddr": ddr}


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="val", return_outputs=False):
    """Sample-weighted mean of (total, base, ddr) and pixel MSE of the prediction Y_hat.

    With return_outputs=True also returns (inputs, trues, preds) as CPU tensors: uint8 inputs /
    trues for occurrence maps, float16 for histograms; preds = Y_hat in float16.
    """
    model.eval()
    sums = torch.zeros(4, device=device)
    n_seen = 0
    outs = {"inputs": [], "trues": [], "preds": []}
    data_dtype = torch.uint8 if criterion.representation == "occurrence" else torch.float16

    for x, y in tqdm(loader, desc=desc, dynamic_ncols=True, disable=not sys.stderr.isatty()):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        output = model(x)
        loss, parts = criterion(output, y)
        pred = criterion.predict(output)
        mse = ((pred - y) ** 2).mean()

        bs = x.shape[0]
        sums += torch.stack([loss, parts["base"], parts["ddr"], mse]) * bs
        n_seen += bs

        if return_outputs:
            outs["inputs"].append(x.to(data_dtype).cpu())
            outs["trues"].append(y.to(data_dtype).cpu())
            outs["preds"].append(pred.half().cpu())

    total, base, ddr, mse = (sums / max(n_seen, 1)).tolist()
    metrics = {"loss": total, "base": base, "ddr": ddr, "mse": mse}
    if return_outputs:
        return metrics, {k: torch.cat(v) for k, v in outs.items()}
    return metrics
