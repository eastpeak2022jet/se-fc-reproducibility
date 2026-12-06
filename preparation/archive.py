"""Write portable NPZ containers with the archived NPY and ZIP layout."""
from zipfile import ZipFile, ZipInfo

import numpy as np


def write_npz(stream, arrays, compression, creator_system, zip64):
    with ZipFile(stream, mode="w", compression=compression) as archive:
        for name, values in arrays.items():
            info = ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = creator_system
            info.compress_type = compression
            with archive.open(info, "w", force_zip64=zip64) as entry:
                np.lib.format.write_array(entry, values, allow_pickle=False)
