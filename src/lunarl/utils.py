import random

import numpy as np


def fix_seed(seed = 0xBadCafe):
    np.random.seed(seed)
    random.seed(seed)