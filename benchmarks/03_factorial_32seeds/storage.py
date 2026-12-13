"""Compact, lossless storage of ordered ten-condition batches."""
import numpy as np
def get_picks(data):
    if "picks" in data.files:
        return data["picks"]
    return data["batches"][data["batch_index"]]
