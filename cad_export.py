from pathlib import Path

import ezdxf
from shapely.geometry import Polygon, MultiPolygon
from shapely.validation import make_valid


class DXFExporter:
    """
    Export polygons or a complete Layout to a DXF file.

    The existing DXF export behaviour is preserved.
    """

    def __init__(self, filename="best_layout.dxf"):
        self.filename = filename

    def export(self, obj):

        output_path = Path(self.filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        doc = ezdxf.new("R2010")

        if "OBJECT" not in doc.layers:
            doc.layers.add(name="OBJECT", color=7)

        if "PIECES" not in doc.layers:
            doc.layers.add(name="PIECES", color=1)

        msp = doc.modelspace()

        # -------------------------------------------------
        # CASE 1 : Layout object
        # -------------------------------------------------
        if hasattr(obj, "placed_pieces"):

            # Draw target boundary
            if obj.target_polygon is not None:
                self._draw_geometry(
                    msp,
                    obj.target_polygon,
                    "OBJECT"
                )

            # Draw every placed inventory piece
            for placed in obj.placed_pieces:

                polygon_to_draw = (
                    placed.intersection_with_target
                    if placed.intersection_with_target is not None
                    else placed.transformed_polygon
                )

                if polygon_to_draw is not None:
                    self._draw_geometry(
                        msp,
                        polygon_to_draw,
                        "PIECES"
                    )

        # -------------------------------------------------
        # CASE 2 : Polygon / MultiPolygon
        # -------------------------------------------------
        else:
            self._draw_geometry(
                msp,
                obj,
                "OBJECT"
            )

        # Preserve the existing export step exactly.
        doc.saveas(str(output_path))

        print(f"DXF saved successfully -> {output_path.resolve()}")

        return str(output_path)

    def _draw_geometry(self, msp, geometry, layer):

        if geometry is None:
            return

        if not geometry.is_valid:
            geometry = make_valid(geometry)

        if geometry.is_empty:
            return

        if isinstance(geometry, Polygon):

            self._add_polygon(
                msp,
                geometry,
                layer
            )

        elif isinstance(geometry, MultiPolygon):

            for poly in geometry.geoms:
                self._add_polygon(
                    msp,
                    poly,
                    layer
                )

    def _add_polygon(self, msp, polygon, layer):

        if polygon.is_empty:
            return

        exterior = [
            (float(x), float(y))
            for x, y in polygon.exterior.coords
        ]

        msp.add_lwpolyline(
            exterior,
            close=True,
            dxfattribs={
                "layer": layer
            },
        )

        for interior in polygon.interiors:

            hole = [
                (float(x), float(y))
                for x, y in interior.coords
            ]

            msp.add_lwpolyline(
                hole,
                close=True,
                dxfattribs={
                    "layer": layer
                },
            )
