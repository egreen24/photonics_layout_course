"""Design-rule checks built on KLayout regions. Distances in micrometres."""

import gdsfactory as gf


def _to_dbu(component: gf.Component, distance: float) -> int:
    return round(distance / component.kcl.dbu)


def width_violations(component: gf.Component, layer: tuple, min_width: float) -> int:
    """Number of places where material on the layer is narrower than min_width."""
    region = component.get_region(layer, merge=True)
    markers = region.width_check(_to_dbu(component, min_width)).polygons().merged()
    return markers.count()


def space_violations(component: gf.Component, layer: tuple, min_space: float) -> int:
    """Number of places where two shapes on the layer are closer than min_space."""
    region = component.get_region(layer, merge=True)
    markers = region.space_check(_to_dbu(component, min_space)).polygons().merged()
    return markers.count()


def outside_floorplan(component: gf.Component, layer: tuple, floorplan_layer: tuple) -> int:
    """Number of shapes on the layer that are not completely inside the floorplan."""
    region = component.get_region(layer, merge=True)
    floorplan = component.get_region(floorplan_layer, merge=True)
    return region.not_inside(floorplan).count()


def check(component: gf.Component, rules: dict[tuple, tuple[float, float]]) -> list[str]:
    """Run width and spacing rules. rules maps layer -> (min_width, min_space)."""
    problems = []
    for layer, (min_width, min_space) in rules.items():
        n = width_violations(component, layer, min_width)
        if n:
            problems.append(f"layer {layer}: {n} width violations (< {min_width} um)")
        n = space_violations(component, layer, min_space)
        if n:
            problems.append(f"layer {layer}: {n} spacing violations (< {min_space} um)")
    return problems