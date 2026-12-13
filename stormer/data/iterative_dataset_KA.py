import fsspec
import gcsfs
import logging
import numpy as np
import os
import time
import torch
import xarray as xr

from earthkit.geo.grids.array import regrid
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

def load_dataset(url_dataset, token="anon", consolidated=True):
    # Connect to Google Cloud Storage
    fs = gcsfs.GCSFileSystem(token=token)
    # Create key/value store
    gcs_store = fs.get_mapper(url_dataset)
    # Load dataset from Zarr store
    ds = xr.open_zarr(gcs_store, consolidated=consolidated)

    return ds

def get_regrid_data(ds, run_time, lead_time, variables):
    in_grid = {"grid": [0.25, 0.25]}
    dx = 360.0 / 256  # 1.40625
    half_dx = dx / 2.0  # 0.703125

    out_grid = {
        "grid": [dx, dx],
        "area": [90.0 - half_dx, 0.0, -90.0 + half_dx, 360.0 - dx],
    }
    
    x = []
    for v in variables:
        level = int(v.split("_")[-1]) if v.split("_")[-1].isdigit() else None
        st_time = time.time()
        
        if level is None:
            var = v
            res_vals, _ = regrid(ds[var].isel(time=run_time+lead_time).values, in_grid=in_grid, out_grid=out_grid)
        else:
            var = "_".join(v.split("_")[:-1])
            res_vals, _ = regrid(ds[var].isel(time=run_time+lead_time).sel(level=level).values, in_grid=in_grid, out_grid=out_grid)

        logger.info(f"Regridding of variable: {var} took {time.time() - st_time} seconds")
        x.append(res_vals)

    return np.stack(x, axis=0)

def get_data(ds, run_time, lead_time, variables):
    x = []

    for v in variables:
        level = int(v.split("_")[-1]) if v.split("_")[-1].isdigit() else None

        if level is None:
            var = v
            x.append(ds[var].isel(time=run_time+lead_time).values)
        else:
            var = "_".join(v.split("_")[:-1])
            x.append(ds[var].isel(time=run_time+lead_time).sel(level=level).values)

    return np.stack(x, axis=0)

# validation and test datasets consist of 1 input and multiple desired outputs at multiple lead times
class MultiLeadtimeDataset(Dataset):
    def __init__(
        self,
        variables,
        transform,
        list_lead_times,
        data_freq=1,
        url_dataset="gs://weatherbench2/datasets/era5/1959-2022-6h-1440x721.zarr"
    ):
        super().__init__()

        # lead times must be divisible by data_freq
        for l in list_lead_times:
            assert l % data_freq == 0, f"Lead time: {l} indivisible by data_freq: {data_freq}"

        self.variables = variables
        self.transform = transform
        self.list_lead_times = list_lead_times
        self.data_freq = data_freq

        self.ds = load_dataset(url_dataset=url_dataset)

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, index):
        st_time = time.time()
        inp_data = get_data(ds=self.ds, run_time=index, lead_time=0, variables=self.variables)
        en_time = time.time()
        print(f"Input data: Shape: {inp_data.shape} :: Load time: {en_time - st_time} seconds")
        
        dict_out = {}
        for lead_time in self.list_lead_times:
            st_time = time.time()
            dict_out[lead_time] = get_data(self.ds, run_time=index, lead_time=lead_time, variables=self.variables)
            en_time = time.time()
            print(f"Output data for lead time: {lead_time} : Shape: {inp_data.shape} :: Load time: {en_time - st_time} seconds")

        inp_data = torch.from_numpy(inp_data)
        dict_out = {lead_time: torch.from_numpy(out) for lead_time, out in dict_out.items()}

        return (
            self.transform(inp_data),
            {lead_time: self.self.transform(out) for lead_time, out in dict_out.items()},
            self.variables
        )