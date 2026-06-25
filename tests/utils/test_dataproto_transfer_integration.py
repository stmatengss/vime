import types

import numpy as np
import torch

from vime.utils.rollout_dataproto import dataproto_to_rollout_data, split_rollout_data_by_dp_dataproto


def test_split_and_materialize_roundtrip_with_dummy_store():
    args = types.SimpleNamespace(
        transfer_backend="mooncake_dataproto",
        mooncake_dataproto_store_init_kwargs={"setup_method": "setup_dummy"},
        mooncake_dataproto_hard_pin=True,
    )
    data = {
        "tokens": [[1, 2, 3], [4, 5], [6, 7, 8, 9]],
        "loss_masks": [[1, 1, 1], [1, 1], [1, 1, 1, 1]],
        "response_lengths": [3, 2, 4],
        "rewards": [0.1, 0.2, 0.3],
        "truncated": [0, 0, 1],
        "rollout_ids": [0, 0, 1],
        "total_lengths": [3, 2, 4],
        "global_batch_sizes": [2, 1],
        "num_microbatches": 2,
    }
    partitions = [[0, 1], [2]]
    micro_batch_indices = [[0, 1], [0]]

    refs = split_rollout_data_by_dp_dataproto(
        args,
        data,
        dp_size=2,
        partitions=partitions,
        micro_batch_indices=micro_batch_indices,
        num_microbatches=2,
        global_batch_sizes=[2, 1],
    )

    assert len(refs) == 2
    for dp_rank, proto in enumerate(refs):
        rollout = dataproto_to_rollout_data(proto)
        assert rollout["partition"] == partitions[dp_rank]
        assert len(rollout["tokens"]) == len(partitions[dp_rank])
        assert all(isinstance(row, torch.Tensor) for row in rollout["tokens"])
        assert rollout["tokens"][0].tolist() == data["tokens"][partitions[dp_rank][0]]
