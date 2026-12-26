"""Sampling-based MPC on NewRL."""


def register(store, project):
    from .scenarios import register as register_scenarios
    from assetx.cook import Recipe

    from .go2 import RECIPE, MENAGERIE_GO2, assetx_go2, build_go2
    from .tasks import G1Carry, G1Climb, Go2Jump, g1_robokit_gains

    store.store(f"{project}:G1RobokitGains", g1_robokit_gains, group="robot")
    store.store(f"{project}:G1Carry", G1Carry, group="task", factory=True)
    store.store(f"{project}:G1Climb", G1Climb, group="task", factory=True)
    register_scenarios(store, project)
    store.store(RECIPE, Recipe(RECIPE, build_go2, MENAGERIE_GO2), group="asset")
    store.store(RECIPE, assetx_go2, group="robot")
    store.store(f"{project}:Go2Jump", Go2Jump, group="task", factory=True)
