from itertools import islice

from tqdm.auto import tqdm


def iter_batches(loader, limit, description):
    if limit > 0:
        iterable = islice(loader, limit)
        total = min(len(loader), limit)
    else:
        iterable = loader
        total = len(loader)

    progress_bar = tqdm(iterable, total=total, desc=description, leave=True)
    for batch_idx, batch in enumerate(progress_bar):
        yield batch_idx, batch, progress_bar
