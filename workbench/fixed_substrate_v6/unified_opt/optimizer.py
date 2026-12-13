"""Reuse tested batch constraints and acquisition without hidden label access."""
from lab_opt.optimizer import Optimizer
from lab_opt.models import GP
import json
from pathlib import Path
from .models import RoleGP


class UnifiedOptimizer(Optimizer):
    """Preserve acquisition policy while exchanging only the GP implementation."""
    def __init__(self, space, method='onehot_qlog', config=None, seed=0):
        self.unified_method = method
        underlying = 'onehot_qlog' if method in ['role_product_qlog', 'role_mix_qlog'] else method
        super().__init__(space, underlying, config, seed)

    def fit(self, architecture=None):
        if architecture is not None or self.unified_method not in ['role_product_qlog', 'role_mix_qlog']:
            return super().fit(architecture)
        if not self.observations: raise ValueError('No observations')
        se = [r.get('yield_se') for r in self.observations]
        if any(v is not None for v in se) and not all(v is not None for v in se):
            raise ValueError('Supply SE for all or none')
        gp = RoleGP(self.space, self.unified_method == 'role_mix_qlog', self.config.get('fit_steps', 100),
                    self.config.get('role_length_profile', 'local'))
        gp.fit(self.observed_indices, [r['yield'] for r in self.observations], se if all(v is not None for v in se) else None)
        self.last_diagnostics = gp.diagnostics
        return gp

    def save_state(self, path):
        super().save_state(path)
        d = json.loads(Path(path).read_text())
        d['unified_method'] = self.unified_method
        Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding='utf-8')

    @classmethod
    def load_state(cls, space, path):
        d = json.loads(Path(path).read_text())
        if d['fingerprint'] != space.fingerprint: raise ValueError('Condition table or encoding changed')
        obj = cls(space, d.get('unified_method', d['method']), d['config'], d['seed'])
        obj.observations, obj.pending, obj.round = d['observations'], d['pending'], d['round']
        return obj
