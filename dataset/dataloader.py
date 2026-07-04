from torch.utils.data import DataLoader


def create_dataloader(dataset, batch_size, shuffle=True, pin_memory=False, num_workers=0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
        num_workers=num_workers,
        # drop last incomplete batch so every batch is exactly batch_size
        drop_last=True,
    )
