import numpy as np
import pytest
import torch

from torch_geometric_temporal.signal import (
    DynamicGraphStaticSignal,
    DynamicGraphStaticSignalBatch,
    DynamicGraphTemporalSignal,
    DynamicGraphTemporalSignalBatch,
    DynamicHeteroGraphStaticSignal,
    DynamicHeteroGraphStaticSignalBatch,
    DynamicHeteroGraphTemporalSignal,
    DynamicHeteroGraphTemporalSignalBatch,
    temporal_signal_split,
)


@pytest.mark.parametrize(
    "signal_type, heterogeneous, temporal_features, batched",
    [
        (DynamicGraphStaticSignal, False, False, False),
        (DynamicGraphStaticSignalBatch, False, False, True),
        (DynamicGraphTemporalSignal, False, True, False),
        (DynamicGraphTemporalSignalBatch, False, True, True),
        (DynamicHeteroGraphStaticSignal, True, False, False),
        (DynamicHeteroGraphStaticSignalBatch, True, False, True),
        (DynamicHeteroGraphTemporalSignal, True, True, False),
        (DynamicHeteroGraphTemporalSignalBatch, True, True, True),
    ],
)
@pytest.mark.parametrize("weights_mode", ["none", "mixed", "wrong_length"])
def test_optional_dynamic_edge_weights(
    signal_type, heterogeneous, temporal_features, batched, weights_mode
):
    relation = ("node", "links", "node")
    edges = [np.array([[0], [1]]), np.array([[1], [0]])]
    weight = np.array([0.25])
    features = np.array([[1.0], [2.0]])
    target = np.array([0, 1])
    batch = np.array([0, 0])

    if heterogeneous:
        edges = [{relation: edge} for edge in edges]
        weight = {relation: weight}
        features = {"node": features}
        target = {"node": target}
        batch = {"node": batch}

    if weights_mode == "none":
        weights = None
    elif weights_mode == "mixed":
        weights = [None, weight]
    else:
        weights = [weight]

    args = [
        edges,
        weights,
        [features, features] if temporal_features else features,
        [target, target],
    ]
    if batched:
        args.append([batch, batch])

    if weights_mode == "wrong_length":
        with pytest.raises(AssertionError, match="Temporal dimension inconsistency"):
            signal_type(*args)
        return

    signal = signal_type(*args)
    assert signal.snapshot_count == 2
    train, test = temporal_signal_split(signal, train_ratio=0.5)
    assert train.snapshot_count == test.snapshot_count == 1

    snapshots = list(signal)
    slices = [train[0], test[0]]
    for sequence in (snapshots, slices):
        assert len(sequence) == 2
        for i, snapshot in enumerate(sequence):
            store = snapshot[relation] if heterogeneous else snapshot
            edge_index = edges[i][relation] if heterogeneous else edges[i]
            torch.testing.assert_close(store.edge_index, torch.LongTensor(edge_index))
            if weights_mode == "mixed" and i == 1:
                expected_weight = weight[relation] if heterogeneous else weight
                torch.testing.assert_close(
                    store.edge_attr, torch.FloatTensor(expected_weight)
                )
            else:
                assert getattr(store, "edge_attr", None) is None
            node_store = snapshot["node"] if heterogeneous else snapshot
            expected_features = features["node"] if heterogeneous else features
            expected_target = target["node"] if heterogeneous else target
            torch.testing.assert_close(
                node_store.x, torch.FloatTensor(expected_features)
            )
            torch.testing.assert_close(node_store.y, torch.LongTensor(expected_target))
            if batched:
                expected_batch = batch["node"] if heterogeneous else batch
                torch.testing.assert_close(
                    node_store.batch, torch.LongTensor(expected_batch)
                )
