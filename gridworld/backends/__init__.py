"""
Backend Abstraction for Grid Environments

Provides pluggable backend implementations for gridworld environments.

Available Backends:
    MiniGridBackend: Standard MiniGrid (gymnasium) implementation
        - Square grid only
        - Full mechanism set (keys, doors, switches, gates, blocks, hazards, teleporters)
        - Partial observability: view cone + fog of war
        - Well tested, production-ready

    MultiGridBackend: Custom multigrid with exotic tilings
        - Square, hexagonal, triangle, 3-4-6-4, 4-8-8 tilings
        - Full mechanism set (keys, doors, switches, gates, hazards, teleporters, zones)
        - Partial observability: view cone + fog of war (BFS-based on adjacency graph)

Feature Comparison (see base.py for full table):
    - MiniGrid: Best for standard square grid tasks, more mature/tested
    - MultiGrid: Required for hex/triangle tilings or zones/teleporters

Usage:
    from gridworld.backends import get_backend

    # Standard square grid
    backend = get_backend("minigrid", render_mode="rgb_array")

    # Exotic tilings (hex, triangle)
    backend = get_backend("multigrid", tiling="triangle", render_mode="rgb_array")
"""

from .base import AbstractGridBackend, GridState

__all__ = [
    "AbstractGridBackend",
    "GridState",
    "MiniGridBackend",
    "MultiGridBackend",
    "get_backend",
]


def __getattr__(name: str):
    # Concrete backends load lazily so importing gridworld.backends (or
    # gridworld.backends.base) never imports minigrid: minigrid-free code
    # paths (the 3D backend, interface/*) depend on that.
    if name == "MiniGridBackend":
        from .minigrid_backend import MiniGridBackend

        globals()[name] = MiniGridBackend
        return MiniGridBackend
    if name == "MultiGridBackend":
        try:
            from .multigrid_backend import MultiGridBackend
        except ImportError:
            MultiGridBackend = None
        globals()[name] = MultiGridBackend
        return MultiGridBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_backend(name: str, **kwargs) -> AbstractGridBackend:
    """
    Get a backend instance by name.

    Args:
        name: Backend name ("minigrid", "multigrid", or "mujoco3d")
        **kwargs: Arguments passed to backend constructor

    Returns:
        Backend instance

    Raises:
        ValueError: If backend name is unknown or unavailable
    """
    if name == "minigrid":
        from .minigrid_backend import MiniGridBackend

        return MiniGridBackend(**kwargs)
    if name == "multigrid":
        try:
            from .multigrid_backend import MultiGridBackend
        except ImportError as exc:
            raise ValueError(
                "MultiGridBackend not available. "
                "Ensure multigrid module is accessible."
            ) from exc
        return MultiGridBackend(**kwargs)
    if name == "mujoco3d":
        from .mujoco3d_backend import Mujoco3DBackend

        # The only place a default state source is named: 3D code never
        # imports it, so swapping MiniGrid out needs no 3D changes.
        state_name = kwargs.pop("state_backend", "minigrid")
        state_kwargs = kwargs.pop("state_backend_kwargs", None) or {}
        return Mujoco3DBackend(get_backend(state_name, **state_kwargs), **kwargs)
    raise ValueError(f"Unknown backend: {name}")


def apply_stuck_rule(backend, death_portal_recovers) -> None:
    """Set the stuck rule (ExperimentConfig.death_portal_recovers) on a backend.

    None leaves the runtime default. A 3D backend forwards to the 2D state
    backend that runs the rules. Fails closed if the backend cannot take the rule.
    """
    if death_portal_recovers is None:
        return
    inner = getattr(backend, "state_backend", backend)
    if not hasattr(inner, "death_portal_recovers"):
        raise ValueError(f"{type(inner).__name__} cannot set the stuck rule (death_portal_recovers)")
    inner.death_portal_recovers = bool(death_portal_recovers)
    env = getattr(inner, "env", None)  # an env already built keeps the rule too
    if env is not None:
        env.death_portal_recovers = bool(death_portal_recovers)
