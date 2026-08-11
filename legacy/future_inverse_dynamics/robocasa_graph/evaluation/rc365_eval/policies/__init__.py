"""Policy registry for closed-loop evaluation."""

from .random_policy import RandomPolicy

POLICIES = {"random": RandomPolicy}


def make(name, **kwargs):
    if name == "graphseer":
        from .graphseer_policy import GraphSeerPolicy
        return GraphSeerPolicy(**kwargs)
    if name == "bc_single":
        from .bc_single_policy import BCSinglePolicy
        return BCSinglePolicy(**kwargs)
    return POLICIES[name](**kwargs)
