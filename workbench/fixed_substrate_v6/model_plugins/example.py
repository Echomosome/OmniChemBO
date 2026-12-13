"""Minimal adapter. Replace the backend with your own SMBO implementation."""
from unified_opt.optimizer import UnifiedOptimizer


def build_optimizer(*,space,method,config,seed):
    # Demonstrates interface only; it is NOT a new or improved algorithm.
    return UnifiedOptimizer(space,method,config,seed)
