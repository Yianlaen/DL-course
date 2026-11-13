from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch.nn as nn

class CNN(nn.Module):

  def __init__(self, n_channels, n_classes):
    """
    Initializes CNN object.

    Args:
      n_channels: number of input channels
      n_classes: number of classes of the classification problem
    """
    super().__init__()
    # TODO: Define the CNN layers.

  def forward(self, x):
    """
    Performs forward pass of the input.

    Args:
      x: input to the network
    Returns:
      out: outputs of the network
    """
    # TODO: Apply the CNN layers and return the logits.
    return out
