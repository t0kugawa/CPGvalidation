import pandas as pd


def write_h5(table, path, key="run"):
    import h5py

    with h5py.File(path, "w") as fh:
        group = fh.create_group(key)
        for name in table.columns:
            values = table[name].to_numpy()
            if values.dtype.kind in "OU":
                values = values.astype("S")
            group.create_dataset(str(name), data=values)


def read_h5(path, key="run"):
    import h5py

    with h5py.File(path, "r") as fh:
        group = fh[key]
        data = {}
        for name, dataset in group.items():
            values = dataset[()]
            if values.dtype.kind == "S":
                values = values.astype(str)
            data[name] = values
    return pd.DataFrame(data)
