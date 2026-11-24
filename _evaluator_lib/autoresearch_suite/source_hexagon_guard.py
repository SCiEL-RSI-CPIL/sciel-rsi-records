"""Local input guard around unchanged upstream hexagon verification rules."""
from .geometry import centered_inner_hexagons, validated_hexagon_parameters


def protect_verifier(module):
    original = module.verify_construction

    def verified(inner, center, side, angle, tol=1e-6):
        arr, center, side, angle = validated_hexagon_parameters(inner, center, side, angle, module.N_HEX)
        shifted, _ = centered_inner_hexagons(arr, center)
        # Translation preserves the construction and the original tolerances;
        # adding unit offsets at huge absolute coordinates would erase edges.
        return original(shifted, (0.0, 0.0), side, angle, tol)

    module.verify_construction = verified
