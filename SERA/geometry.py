import numpy as np
VARIABLE_NAMES = ['Wsub', 'wp', 'wc', 'w3', 'w1', 'w2', 'l1', 'l2', 'wf', 'lf', 'lm', 'wm']

DIM = len(VARIABLE_NAMES)

FULL_LB = np.array([6.9, 1.0, 0.2, 0.2, 0.5, 0.4, 4.0, 1.5, 0.1, 1.2, 1.0, 0.05])

FULL_UB = np.array([9.0, 2.0, 1.0, 0.8, 1.0, 0.8, 6.5, 3.0, 0.6, 3.6, 3.0, 0.25])

INIT_LB = np.array([7.3, 1.5, 0.2, 0.35, 0.5, 0.4, 4.0, 1.5, 0.1, 2.1, 1.0, 0.05])

INIT_UB = np.array([9.0, 2.0, 0.65, 0.8, 0.65, 0.52, 4.9, 2.35, 0.3, 3.6, 2.5, 0.17])
