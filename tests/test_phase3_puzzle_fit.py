from shapely.geometry import Polygon

from geometry_utils import _as_valid
from models import EnvironmentBounds, InventoryPiece
from phase3_layout import GreedyPlacementEngine


def test_puzzle_fit_allows_edge_touching_placement():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    bounds = EnvironmentBounds(width=200, height=200)

    piece = InventoryPiece(
        piece_id="rect",
        polygon=_as_valid(Polygon([(0, 0), (50, 0), (50, 50), (0, 50)])),
    )
    engine = GreedyPlacementEngine(
        inventory=[piece],
        target_polygon=target,
        bounds=bounds,
        n_structural_zones=1,
        rotation_candidates=[0],
    )

    # This candidate sits next to an existing piece at x=50.  Touching that
    # edge is allowed; only positive-area intersection is forbidden.
    remaining = _as_valid(Polygon([(50, 0), (100, 0), (100, 100), (50, 100)]))
    cand = engine._try_placement(piece, remaining, 75, 25, 0)

    assert cand is not None
    assert cand.coverage > 0
    assert cand.dx is not None
    assert cand.dy is not None


def test_final_layout_is_inside_target_and_has_no_area_overlap():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    bounds = EnvironmentBounds(width=200, height=200)
    pieces = [
        InventoryPiece(
            piece_id=f"piece-{i}",
            polygon=_as_valid(Polygon([(0, 0), (70, 0), (70, 70), (0, 70)])),
        )
        for i in range(4)
    ]
    engine = GreedyPlacementEngine(
        inventory=pieces,
        target_polygon=target,
        bounds=bounds,
        n_structural_zones=2,
        rotation_candidates=[0, 90],
        min_remaining_area=1.0,
    )

    layout = engine.run()
    kept = [p.intersection_with_target for p in layout.placed_pieces]

    assert kept
    assert all(poly.difference(target).area <= 1e-6 for poly in kept)
    for i, first in enumerate(kept):
        for second in kept[i + 1:]:
            assert first.intersection(second).area <= 1e-6


def test_local_search_offsets_stay_compact():
    target = _as_valid(Polygon([(0, 0), (100, 0), (100, 100), (0, 100)]))
    bounds = EnvironmentBounds(width=200, height=200)
    piece = InventoryPiece(
        piece_id="rect",
        polygon=_as_valid(Polygon([(0, 0), (50, 0), (50, 50), (0, 50)])),
    )
    engine = GreedyPlacementEngine(
        inventory=[piece],
        target_polygon=target,
        bounds=bounds,
        n_structural_zones=1,
        rotation_candidates=[0],
    )

    offsets = engine._build_search_offsets(piece_size=50.0, step=20.0, refine=False)
    refined = engine._build_search_offsets(piece_size=50.0, step=20.0, refine=True)

    assert len(offsets) == 9
    assert len(refined) == 9
    assert (0, 0) in offsets
    assert all(abs(dx) <= 20.0 for dx, _ in offsets)
