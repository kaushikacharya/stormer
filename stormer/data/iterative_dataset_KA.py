import fsspec
import gcsfs
import logging
import numpy as np
import os
import time
import torch
import xarray as xr

from earthkit.geo.grids.array import regrid
from pathlib import Path
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

def load_dataset(url_dataset, token="anon", consolidated=True):
    """
    Load dataset
    """
    # Connect to Google Cloud Storage
    fs = gcsfs.GCSFileSystem(token=token)
    # Create key/value store
    gcs_store = fs.get_mapper(url_dataset)
    # Load dataset from Zarr store
    ds = xr.open_zarr(gcs_store, consolidated=consolidated)

    return ds

def get_regrid_data(ds, time_index, variables, dtype=np.float32):
    """
    Regrid 0.25 degree resolution to 1.40625 degree
    """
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
            res_vals, _ = regrid(ds[var].isel(time=time_index).values, in_grid=in_grid, out_grid=out_grid)
        else:
            var = "_".join(v.split("_")[:-1])
            res_vals, _ = regrid(ds[var].isel(time=time_index).sel(level=level).values, in_grid=in_grid, out_grid=out_grid)

        print(f"Regridding of variable: {var} took {time.time() - st_time} seconds")
        x.append(res_vals)

    return np.stack(x, axis=0, dtype=dtype)

def get_data(ds, time_index, variables):
    x = []

    for v in variables:
        level = int(v.split("_")[-1]) if v.split("_")[-1].isdigit() else None

        if level is None:
            st_time = time.time()
            var = v
            val = ds[var].isel(time=time_index).values
            en_time = time.time()
            print(f"Loaded variable: {v} :: Shape: {val.shape} :: Load time: {en_time - st_time} seconds")
            x.append(val)
        else:
            st_time = time.time()
            var = "_".join(v.split("_")[:-1])
            # val = ds[var].isel(time=time_index).sel(level=level).values
            val = ds[var].sel(time=ds.coords["time"][time_index].values, level=level).values
            en_time = time.time()
            print(f"Loaded variable: {v} :: Shape: {val.shape} :: Load time: {en_time - st_time} seconds")
            x.append(val)

    return np.stack(x, axis=0)

# validation and test datasets consist of 1 input and multiple desired outputs at multiple lead times
class MultiLeadtimeDataset(Dataset):
    def __init__(
        self,
        variables,
        transform,
        list_lead_times,
        data_freq=6,
        url_dataset="gs://weatherbench2/datasets/era5/1959-2022-6h-1440x721.zarr",
        load_data_from_file=True
    ):
        super().__init__()

        # lead times must be divisible by data_freq
        for l in list_lead_times:
            assert l % data_freq == 0, f"Lead time: {l} indivisible by data_freq: {data_freq}"

        self.variables = variables
        self.transform = transform
        self.list_lead_times = list_lead_times # hours
        self.data_freq = data_freq # hours

        self.ds = load_dataset(url_dataset=url_dataset)
        self.load_data_from_file = load_data_from_file

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, index):
        flag_regrid_data = True
        ROOT_DIR = Path(__file__).resolve().parents[2]
        
        if flag_regrid_data:
            inp_file_path = os.path.join(ROOT_DIR, "data", "ERA5", f"128x256_{index}.npy")
        else:
            inp_file_path = os.path.join(ROOT_DIR, "data", "ERA5", f"721x1440_{index}.npy")
        
        inp_file_loaded = False
        if self.load_data_from_file and os.path.exists(inp_file_path):
            st_time = time.time()
            inp_data = np.load(inp_file_path) # mmap_mode="r"
            en_time = time.time()
            print(f"Input data: Shape: {inp_data.shape} :: Load time from local file: {en_time - st_time} seconds")
            inp_file_loaded = True

        if not inp_file_loaded:
            st_time = time.time()
            if flag_regrid_data:
                inp_data = get_regrid_data(ds=self.ds, time_index=index, variables=self.variables)
            else:
                inp_data = get_data(ds=self.ds, time_index=index, variables=self.variables)
            en_time = time.time()
            print(f"Input data: Shape: {inp_data.shape} :: Load time: {en_time - st_time} seconds")

            # Save file for quick load in future
            os.makedirs(os.path.dirname(inp_file_path), exist_ok=True)

            st_time = time.time()
            np.save(inp_file_path, inp_data)
            en_time = time.time()
            print(f"Save time: {en_time - st_time} seconds")
        
        dict_out = {}
        for lead_time in self.list_lead_times:
            lead_time_index = index + (lead_time // self.data_freq)
            print(f"Fetch data for time index: {lead_time_index}")
            
            if flag_regrid_data:
                out_file_path = os.path.join(ROOT_DIR, "data", "ERA5", f"128x256_{lead_time_index}.npy")
            else:
                out_file_path = os.path.join(ROOT_DIR, "data", "ERA5", f"721x1440_{lead_time_index}.npy")
            
            out_file_loaded = False

            if self.load_data_from_file and os.path.exists(out_file_path):
                st_time = time.time()
                out_data = np.load(out_file_path)
                en_time = time.time()
                print(f"Output data: Time Index: {lead_time_index} :: Shape: {out_data.shape} :: Load time from local file: {en_time - st_time} seconds")
                out_file_loaded = True

            if not out_file_loaded:
                st_time = time.time()
                if flag_regrid_data:
                    out_data = get_regrid_data(ds=self.ds, time_index=lead_time_index, variables=self.variables)
                else:
                    out_data = get_data(ds=self.ds, time_index=lead_time_index, variables=self.variables)
                en_time = time.time()
                print(f"Output data for lead time: {lead_time} : Shape: {out_data.shape} :: Load time: {en_time - st_time} seconds")

                # Save file for quick load in future
                st_time = time.time()
                np.save(out_file_path, out_data)
                en_time = time.time()
                print(f"Save time: {en_time - st_time} seconds")

            dict_out[lead_time] = out_data

        inp_data = torch.from_numpy(inp_data)
        dict_out = {lead_time: torch.from_numpy(out) for lead_time, out in dict_out.items()}

        return (
            self.transform(inp_data),
            {lead_time: self.transform(out) for lead_time, out in dict_out.items()},
            self.variables
        )
