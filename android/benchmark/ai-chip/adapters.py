# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------
from collections.abc import Iterator
from typing import Any, Generic, TypeVar, overload

import torch
from torch import nn

T = TypeVar("T", bound=nn.Module)


class TypedModuleList(nn.ModuleList, Generic[T]):
    """Identical to nn.ModuleList with valid typings for indexing."""

    def __iter__(self) -> Iterator[T]:
        return super().__iter__()  # type: ignore[return-value,unused-ignore]

    def append(self, module: T) -> "TypedModuleList[T]":  # type: ignore[override]
        return super().append(module)  # type: ignore[return-value,unused-ignore]

    @overload
    def __getitem__(self, idx: slice) -> "TypedModuleList[T]": ...

    @overload
    def __getitem__(self, idx: int) -> T: ...

    def __getitem__(self, idx: int | slice) -> T | "TypedModuleList[T]":
        return super().__getitem__(idx)  # type: ignore[return-value]

    def __setitem__(self, idx: int, module: T) -> None:  # type: ignore[override]
        super().__setitem__(idx, module)


class Conv2DWithBias(nn.Conv2d):
    """Identical to nn.Conv2D, but bias is strongly typed as non-None."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if "bias" in kwargs:
            assert kwargs["bias"]
        else:
            kwargs["bias"] = True
        super().__init__(*args, **kwargs)
        assert self.bias is not None
        self.bias: torch.Tensor


class Conv2dLinear(torch.nn.Module):
    """
    A class to convert a Linear layer to a Conv2D layer with a 1x1 kernel.

    This allows the linear transformation to be applied to the channel dimension
    at each spatial location in the input tensor.

    Parameters
    ----------
    linear
        The original linear layer to be converted.
    """

    def __init__(self, linear: torch.nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        # Initialize a Conv2D layer with a 1x1 kernel to mimic the Linear layer
        self.conv = torch.nn.Conv2d(
            in_channels=self.in_features,
            out_channels=self.out_features,
            kernel_size=1,
            bias=(linear.bias is not None),
        )

        # Copy the weights from the Linear layer to the Conv2D layer
        self.conv.weight.data.copy_(
            linear.weight.data.view(self.out_features, self.in_features, 1, 1)
        )

        # Copy the bias if it exists
        if linear.bias is not None and self.conv.bias is not None:
            self.conv.bias.data.copy_(linear.bias.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward-pass routine for the Conv2D layer.

        Parameters
        ----------
        x
            The input tensor in NCHW format.

        Returns
        -------
        output_tensor : torch.Tensor
            The output tensor after applying the Conv2D transformation.
        """
        return self.conv(x)


