from itertools import islice

from tqdm.auto import tqdm


class _NoOpProgress:
    def set_postfix(self, **_):
        return None


def iter_batches(loader, limit, description, enabled=True):
    if limit > 0:
        iterable = islice(loader, limit)
        total = min(len(loader), limit)
    else:
        iterable = loader
        total = len(loader)

    progress_bar = tqdm(iterable, total=total, desc=description, leave=True, disable=not enabled)
    for batch_idx, batch in enumerate(progress_bar):
        yield batch_idx, batch, progress_bar if enabled else _NoOpProgress()
