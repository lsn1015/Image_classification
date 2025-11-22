# -*- coding: utf-8 -*-
"""
Create Date Time : 2025/11/14 20:09
Create User : sunny
Desc : Loose Function
"""

import torch.nn as nn


def build_losses(**kwargs):
    return nn.CrossEntropyLoss()
