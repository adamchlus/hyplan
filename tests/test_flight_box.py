"""Tests for hyplan.flight_box."""

from typing import ClassVar

import pytest
from shapely.geometry import Polygon

from hyplan.exceptions import HyPlanValueError
from hyplan.flight_box import (
    _validate_inputs,
    altitude_msl_for_pixel_size,
    box_around_center_line,
    box_around_center_terrain,
    box_around_polygon,
    box_around_polygon_terrain,
)
from hyplan.instruments import AVIRIS3, UAVSAR_Lband
from hyplan.units import ureg


class TestBoxAroundCenterLine:
    def test_generates_lines(self):
        sensor = AVIRIS3()
        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            lat0=34.0,
            lon0=-118.0,
            azimuth=0.0,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=ureg.Quantity(10000, "meter"),
            box_name="TestBox",
        )
        assert len(lines) > 0
        assert all(fl.box_name == "TestBox" for fl in lines)
        for fl in lines:
            assert fl.altitude_msl.m_as("meter") == pytest.approx(6000)

    def test_overlap_changes_count(self):
        sensor = AVIRIS3()
        kwargs = {
            "instrument": sensor,
            "altitude_msl": ureg.Quantity(6000, "meter"),
            "lat0": 34.0,
            "lon0": -118.0,
            "azimuth": 0.0,
            "box_length": ureg.Quantity(50000, "meter"),
            "box_width": ureg.Quantity(20000, "meter"),
            "box_name": "TestBox",
        }
        lines_20 = box_around_center_line(overlap=20, **kwargs)
        lines_50 = box_around_center_line(overlap=50, **kwargs)
        # More overlap → more lines
        assert len(lines_50) >= len(lines_20)


    def test_mixed_units(self):
        """box_width in km and swath in m must produce correct line count."""
        sensor = AVIRIS3()
        altitude = ureg.Quantity(20000, "feet")
        swath = sensor.swath_width(altitude)
        spacing = swath * (1 - 20 / 100)

        box_width_km = ureg.Quantity(15, "km")
        import numpy as np
        expected = max(1, int(np.ceil(
            (box_width_km / spacing).m_as("dimensionless")
        )))

        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=altitude,
            lat0=36.8,
            lon0=-121.9,
            azimuth=0.0,
            box_length=ureg.Quantity(30, "km"),
            box_width=box_width_km,
            box_name="MixedUnits",
            overlap=20.0,
        )
        assert len(lines) == expected
        # Lines should not span more than a fraction of a degree for a 15 km box
        lons = [fl.lon1 for fl in lines]
        assert max(lons) - min(lons) < 1.0

    def test_lines_centered_on_box(self):
        """Flight lines should be symmetric around the box center."""
        sensor = AVIRIS3()
        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            lat0=34.0,
            lon0=-118.0,
            azimuth=0.0,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=ureg.Quantity(10000, "meter"),
            box_name="Sym",
        )
        lons = sorted([fl.lon1 for fl in lines])
        center_lon = -118.0
        # Mean longitude of lines should be close to the box center
        assert abs(sum(lons) / len(lons) - center_lon) < 0.01


class TestFlightLineCount:
    """Verify that nlines produces exactly nlines flight lines (no off-by-one)."""

    def _make_lines(self, nlines_target):
        """Helper: choose box_width so that nlines == nlines_target exactly."""
        sensor = AVIRIS3()
        altitude = ureg.Quantity(6000, "meter")
        swath = sensor.swath_width(altitude)
        spacing = swath * (1 - 20 / 100)
        # box_width that makes ceil(box_width / spacing) == nlines_target
        box_width = spacing * (nlines_target - 0.5)
        return box_around_center_line(
            instrument=sensor,
            altitude_msl=altitude,
            lat0=34.0,
            lon0=-118.0,
            azimuth=0.0,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=box_width,
            box_name="CountTest",
            overlap=20.0,
        )

    def test_even_nlines_count(self):
        """nlines=4 must produce exactly 4 flight lines."""
        lines = self._make_lines(4)
        assert len(lines) == 4

    def test_odd_nlines_count(self):
        """nlines=5 must produce exactly 5 flight lines."""
        lines = self._make_lines(5)
        assert len(lines) == 5

    def test_single_line_centered(self):
        """nlines=1 must produce exactly 1 flight line at the box center."""
        sensor = AVIRIS3()
        altitude = ureg.Quantity(6000, "meter")
        swath = sensor.swath_width(altitude)
        # box_width smaller than one swath spacing → nlines=1
        box_width = swath * 0.5
        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=altitude,
            lat0=34.0,
            lon0=-118.0,
            azimuth=0.0,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=box_width,
            box_name="SingleLine",
            overlap=20.0,
        )
        assert len(lines) == 1
        # The single line should pass through the box center
        assert abs(lines[0].lon1 - (-118.0)) < 0.01 or abs(lines[0].lon2 - (-118.0)) < 0.01


class TestBoxAroundPolygon:
    def test_generates_lines(self):
        sensor = AVIRIS3()
        poly = Polygon([
            (-118.1, 33.9), (-117.9, 33.9),
            (-117.9, 34.1), (-118.1, 34.1),
        ])
        lines = box_around_polygon(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            polygon=poly,
            azimuth=0.0,
            box_name="PolyBox",
        )
        assert len(lines) > 0
        assert all(fl.box_name == "PolyBox" for fl in lines)

    def test_line_length_matches_polygon_extent(self):
        """Flight lines should be roughly as long as the polygon's along-track extent."""
        sensor = AVIRIS3()
        # E-W elongated polygon: ~40 km wide, ~12 km tall
        poly = Polygon([
            (-120.20, 34.05), (-120.05, 34.00), (-119.80, 34.00),
            (-119.75, 34.03), (-119.80, 34.08), (-120.05, 34.09),
            (-120.15, 34.08), (-120.20, 34.05),
        ])
        lines = box_around_polygon(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            polygon=poly,
            azimuth=90.0,
            clip_to_polygon=False,
        )
        # Lines at azimuth=90 should be ~40 km long (E-W), not ~12 km
        line_len_km = lines[0].length.m_as(ureg.km)
        assert line_len_km > 30, f"Line length {line_len_km:.1f} km is too short for E-W polygon"
        # Should have few cross-track lines (~12 km / ~3.5 km spacing)
        assert len(lines) < 10, f"Too many lines ({len(lines)}) for a 12 km cross-track extent"


class TestBoxAroundPolygonTerrain:
    # Small, flat polygon over the Mojave Desert (low elevation, minimal terrain variation)
    poly = Polygon([
        (-116.1, 34.8), (-115.9, 34.8),
        (-115.9, 35.0), (-116.1, 35.0),
    ])
    altitude = ureg.Quantity(6000, "meter")

    def test_linescanner(self):
        sensor = AVIRIS3()
        lines = box_around_polygon_terrain(
            instrument=sensor,
            altitude_msl=self.altitude,
            polygon=self.poly,
            azimuth=0.0,
            box_name="TerrainLS",
            overlap=20,
        )
        assert len(lines) > 0
        assert all("TerrainLS" in fl.site_name for fl in lines)
        assert all(fl.box_name == "TerrainLS" for fl in lines)

    def test_sar(self):
        lband = UAVSAR_Lband()
        lines = box_around_polygon_terrain(
            instrument=lband,
            altitude_msl=self.altitude,
            polygon=self.poly,
            azimuth=0.0,
            box_name="TerrainSAR",
            overlap=10,
        )
        assert len(lines) > 0
        assert all("TerrainSAR" in fl.site_name for fl in lines)

    def test_invalid_sensor(self):
        with pytest.raises(HyPlanValueError, match="swath_width"):
            box_around_polygon_terrain(
                instrument=object(),
                altitude_msl=self.altitude,
                polygon=self.poly,
            )

    def test_mode2_has_no_altitude_agl(self):
        lines = box_around_polygon_terrain(
            instrument=AVIRIS3(),
            altitude_msl=self.altitude,
            polygon=self.poly,
            azimuth=0.0,
            overlap=20,
        )
        assert len(lines) > 0
        assert all(fl.altitude_agl is None for fl in lines)
        assert all("altitude_agl" not in fl.to_geojson()["properties"] for fl in lines)

    def test_mode3_unclipped_altitude_agl_equals_target(self):
        target = ureg.Quantity(3000, "meter")
        lines = box_around_polygon_terrain(
            instrument=AVIRIS3(),
            altitude_msl=self.altitude,
            polygon=self.poly,
            azimuth=0.0,
            overlap=20,
            target_agl=target,
            clip_to_polygon=False,
        )
        assert len(lines) > 0
        for fl in lines:
            assert fl.altitude_agl.m_as("meter") == pytest.approx(3000)
            assert fl.to_geojson()["properties"]["altitude_agl"] == pytest.approx(3000)

    def test_mode3_clipped_segments_resampled(self):
        lines = box_around_polygon_terrain(
            instrument=AVIRIS3(),
            altitude_msl=self.altitude,
            polygon=self.poly,
            azimuth=0.0,
            overlap=20,
            target_agl=ureg.Quantity(3000, "meter"),
        )
        assert len(lines) > 0
        for fl in lines:
            assert fl.terrain_elevation is not None
            assert fl.altitude_agl.m_as("meter") == pytest.approx(3000, abs=200)

    def test_insufficient_clearance(self):
        # Terrain in Mojave is ~600–900 m; 100 m MSL is below it
        with pytest.raises(HyPlanValueError, match="clearance"):
            box_around_polygon_terrain(
                instrument=AVIRIS3(),
                altitude_msl=ureg.Quantity(100, "meter"),
                polygon=self.poly,
                safe_altitude=ureg.Quantity(300, "meter"),
            )


class TestAltitudeMslForPixelSize:
    """Tests for altitude_msl_for_pixel_size."""

    # Small, flat polygon over the Mojave Desert (low elevation)
    poly = Polygon([
        (-116.1, 34.8), (-115.9, 34.8),
        (-115.9, 35.0), (-116.1, 35.0),
    ])

    def test_returns_quantity(self):
        import numpy as np

        from hyplan.terrain import generate_demfile

        sensor = AVIRIS3()
        lats = np.array([34.8, 35.0])
        lons = np.array([-116.1, -115.9])
        dem_file = generate_demfile(lats, lons)

        result = altitude_msl_for_pixel_size(
            instrument=sensor,
            pixel_size=ureg.Quantity(5, "meter"),
            dem_file=dem_file,
        )
        assert hasattr(result, "magnitude")
        assert result.m_as("meter") > 0

    def test_larger_pixel_gives_higher_altitude(self):
        import numpy as np

        from hyplan.terrain import generate_demfile

        sensor = AVIRIS3()
        lats = np.array([34.8, 35.0])
        lons = np.array([-116.1, -115.9])
        dem_file = generate_demfile(lats, lons)

        alt_small = altitude_msl_for_pixel_size(
            instrument=sensor,
            pixel_size=ureg.Quantity(3, "meter"),
            dem_file=dem_file,
        )
        alt_large = altitude_msl_for_pixel_size(
            instrument=sensor,
            pixel_size=ureg.Quantity(10, "meter"),
            dem_file=dem_file,
        )
        # Larger pixel size requires higher altitude
        assert alt_large.m_as("meter") > alt_small.m_as("meter")


class TestBoxAroundPolygonEdgeCases:
    """Edge cases for box_around_polygon."""

    def test_invalid_polygon_type_raises(self):
        sensor = AVIRIS3()
        with pytest.raises(HyPlanValueError, match="Polygon"):
            box_around_polygon(
                instrument=sensor,
                altitude_msl=ureg.Quantity(6000, "meter"),
                polygon="not_a_polygon",
            )

    def test_small_polygon_produces_lines(self):
        """A very small polygon should still produce at least one line."""
        sensor = AVIRIS3()
        tiny_poly = Polygon([
            (-118.001, 33.999), (-117.999, 33.999),
            (-117.999, 34.001), (-118.001, 34.001),
        ])
        lines = box_around_polygon(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            polygon=tiny_poly,
            azimuth=0.0,
            clip_to_polygon=False,
        )
        assert len(lines) >= 1

    def test_no_azimuth_uses_minimum_rotated_rectangle(self):
        """When azimuth=None, the function should auto-detect orientation."""
        sensor = AVIRIS3()
        poly = Polygon([
            (-118.1, 33.9), (-117.9, 33.9),
            (-117.9, 34.1), (-118.1, 34.1),
        ])
        lines = box_around_polygon(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            polygon=poly,
            azimuth=None,
            box_name="AutoAz",
            clip_to_polygon=False,
        )
        assert len(lines) > 0
        # All lines should have site_name containing box_name
        for fl in lines:
            assert "AutoAz" in fl.site_name

    def test_clip_to_polygon_false(self):
        """When clip_to_polygon=False, all lines should have the same length
        (no clipping applied), vs clipped lines which may be shorter."""
        sensor = AVIRIS3()
        poly = Polygon([
            (-118.1, 33.9), (-117.9, 33.9),
            (-117.9, 34.1), (-118.1, 34.1),
        ])
        lines_unclipped = box_around_polygon(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            polygon=poly,
            azimuth=0.0,
            clip_to_polygon=False,
        )
        # Without clipping, all lines should have the same length
        lengths = [fl.length.m_as("meter") for fl in lines_unclipped]
        for length in lengths:
            assert length == pytest.approx(lengths[0], rel=0.01)


class TestValidateInputs:
    """Tests for the _validate_inputs helper."""

    def test_negative_altitude_raises(self):
        with pytest.raises(HyPlanValueError):
            _validate_inputs(altitude=ureg.Quantity(-100, "meter"))

    def test_zero_box_length_raises(self):
        with pytest.raises(HyPlanValueError):
            _validate_inputs(box_length=ureg.Quantity(0, "meter"))

    def test_overlap_out_of_range_raises(self):
        with pytest.raises(HyPlanValueError):
            _validate_inputs(overlap=150)
        with pytest.raises(HyPlanValueError):
            _validate_inputs(overlap=-10)

    def test_invalid_starting_point_raises(self):
        with pytest.raises(HyPlanValueError):
            _validate_inputs(starting_point="middle")

    def test_valid_inputs_pass(self):
        """Valid inputs should not raise."""
        _validate_inputs(
            altitude=ureg.Quantity(6000, "meter"),
            box_length=ureg.Quantity(50000, "meter"),
            overlap=20,
            azimuth=45.0,
            starting_point="center",
        )

    def test_wrong_dimensionality_raises(self):
        """A Quantity with wrong units (e.g. seconds) should raise."""
        with pytest.raises(HyPlanValueError):
            _validate_inputs(altitude=ureg.Quantity(5, "second"))

    def test_invalid_azimuth_type_raises(self):
        with pytest.raises(HyPlanValueError):
            _validate_inputs(azimuth="north")

    def test_bool_azimuth_raises(self):
        with pytest.raises(HyPlanValueError):
            _validate_inputs(azimuth=True)

    def test_int_azimuth_accepted(self):
        validated = _validate_inputs(azimuth=90)
        assert validated["azimuth"] == pytest.approx(90.0)

    def test_returned_azimuth_is_wrapped(self):
        validated = _validate_inputs(azimuth=270.0)
        assert validated["azimuth"] == pytest.approx(-90.0)

    def test_int_box_dimensions_accepted(self):
        validated = _validate_inputs(
            altitude=6000, box_length=50000, box_width=10000,
        )
        assert validated["box_length"] == 50000

    def test_bool_box_dimension_raises(self):
        with pytest.raises(HyPlanValueError):
            _validate_inputs(box_length=True)


class TestBoxAroundCenterLineValidation:
    """Input validation edge cases for box_around_center_line."""

    def test_invalid_instrument_raises(self):
        with pytest.raises(HyPlanValueError, match="swath_width"):
            box_around_center_line(
                instrument=object(),
                altitude_msl=ureg.Quantity(6000, "meter"),
                lat0=34.0, lon0=-118.0,
                azimuth=0.0,
                box_length=ureg.Quantity(50000, "meter"),
                box_width=ureg.Quantity(10000, "meter"),
            )

    def test_alternate_direction_false(self):
        """All lines should have the same direction when alternate_direction=False."""
        sensor = AVIRIS3()
        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            lat0=34.0, lon0=-118.0,
            azimuth=0.0,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=ureg.Quantity(10000, "meter"),
            alternate_direction=False,
        )
        # When not alternating, all forward azimuths should be similar
        # Normalize to [0, 360) to handle wrap-around (e.g. 0 vs 360)
        azimuths = [fl.az12.magnitude % 360 for fl in lines]
        for az in azimuths:
            diff = abs(az - azimuths[0])
            # Handle wrap-around: 0 and 360 are equivalent
            diff = min(diff, 360 - diff)
            assert diff < 1.0, f"Azimuth {az} differs from {azimuths[0]} by {diff}"

    def test_starting_point_edge(self):
        """starting_point='edge' should start from the edge, not center."""
        sensor = AVIRIS3()
        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            lat0=34.0, lon0=-118.0,
            azimuth=0.0,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=ureg.Quantity(10000, "meter"),
            starting_point="edge",
        )
        assert len(lines) > 0

    def test_invalid_starting_point_raises(self):
        """An unsupported starting_point must raise instead of crashing
        with an UnboundLocalError."""
        sensor = AVIRIS3()
        with pytest.raises(HyPlanValueError, match="starting_point"):
            box_around_center_line(
                instrument=sensor,
                altitude_msl=ureg.Quantity(6000, "meter"),
                lat0=34.0, lon0=-118.0,
                azimuth=0.0,
                box_length=ureg.Quantity(50000, "meter"),
                box_width=ureg.Quantity(10000, "meter"),
                starting_point="middle",
            )

    def test_int_azimuth_accepted(self):
        """An integer azimuth must be accepted like a float."""
        sensor = AVIRIS3()
        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            lat0=34.0, lon0=-118.0,
            azimuth=90,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=ureg.Quantity(10000, "meter"),
        )
        assert len(lines) > 0
        assert lines[0].az12.magnitude % 360 == pytest.approx(90.0, abs=1.0)

    def test_first_line_honors_requested_azimuth(self):
        """With alternate_direction=True the first line flies the
        requested azimuth; subsequent lines alternate."""
        sensor = AVIRIS3()
        lines = box_around_center_line(
            instrument=sensor,
            altitude_msl=ureg.Quantity(6000, "meter"),
            lat0=34.0, lon0=-118.0,
            azimuth=0.0,
            box_length=ureg.Quantity(50000, "meter"),
            box_width=ureg.Quantity(10000, "meter"),
            alternate_direction=True,
        )
        assert len(lines) >= 2
        azimuths = [fl.az12.magnitude % 360 for fl in lines]
        assert min(azimuths[0], 360 - azimuths[0]) < 1.0  # ~0° (on-azimuth)
        assert azimuths[1] == pytest.approx(180.0, abs=1.0)  # reversed


class TestLineFields:
    """site_description, investigator, metadata and sample_terrain arguments."""

    poly = TestBoxAroundPolygonTerrain.poly
    fields: ClassVar = {
        "site_description": "Test area",
        "investigator": "PI",
        "metadata": {"campaign": "X", "tags": ["a"]},
    }

    def _center_kwargs(self):
        return {
            "instrument": AVIRIS3(),
            "altitude_msl": ureg.Quantity(6000, "meter"),
            "lat0": 34.9,
            "lon0": -116.0,
            "azimuth": 0.0,
            "box_length": ureg.Quantity(20000, "meter"),
            "box_width": ureg.Quantity(10000, "meter"),
        }

    def _polygon_kwargs(self):
        return {
            "instrument": AVIRIS3(),
            "altitude_msl": ureg.Quantity(6000, "meter"),
            "polygon": self.poly,
            "azimuth": 0.0,
        }

    def _check_fields(self, lines):
        assert len(lines) >= 2
        for fl in lines:
            assert fl.site_description == "Test area"
            assert fl.investigator == "PI"
            assert fl.metadata == {"campaign": "X", "tags": ["a"]}
        lines[0].metadata["tags"].append("b")
        assert lines[1].metadata == {"campaign": "X", "tags": ["a"]}
        assert self.fields["metadata"] == {"campaign": "X", "tags": ["a"]}

    @pytest.fixture
    def fake_dem(self, monkeypatch):
        calls = []

        def fake_generate(latitude, longitude):
            calls.append((latitude, longitude))
            return "dem.tif"

        monkeypatch.setattr("hyplan.terrain.generate_demfile", fake_generate)
        monkeypatch.setattr(
            "hyplan.terrain.terrain_elevation_along_track",
            lambda flight_line, dem_file, precision=100.0: {"min": 900.0, "mean": 1000.0, "max": 1100.0},
        )
        return calls

    @pytest.mark.parametrize("starting_point", ["center", "edge"])
    def test_center_line_fields(self, starting_point):
        self._check_fields(box_around_center_line(
            **self._center_kwargs(), starting_point=starting_point, **self.fields,
        ))

    @pytest.mark.parametrize("clip", [True, False])
    def test_polygon_fields(self, clip):
        self._check_fields(box_around_polygon(
            **self._polygon_kwargs(), clip_to_polygon=clip, **self.fields,
        ))

    @pytest.mark.parametrize("target_agl", [None, ureg.Quantity(3000, "meter")])
    def test_polygon_terrain_fields(self, target_agl):
        self._check_fields(box_around_polygon_terrain(
            **self._polygon_kwargs(), target_agl=target_agl, **self.fields,
        ))

    def test_center_terrain_fields_and_sample_terrain(self):
        lines = box_around_center_terrain(
            **self._center_kwargs(), sample_terrain=True, **self.fields,
        )
        assert all(fl.altitude_agl is not None for fl in lines)
        self._check_fields(lines)

    def test_defaults(self):
        for fl in box_around_polygon(**self._polygon_kwargs()):
            assert fl.site_description is None
            assert fl.investigator is None
            assert fl.metadata == {}

    def test_reserved_metadata_key_raises(self):
        with pytest.raises(HyPlanValueError, match="reserved"):
            box_around_polygon(**self._polygon_kwargs(), metadata={"site_name": "x"})

    def test_flat_box_uses_no_dem_by_default(self, fake_dem):
        lines = box_around_polygon(**self._polygon_kwargs())
        assert fake_dem == []
        assert all(fl.altitude_agl is None for fl in lines)

    def test_flat_box_sample_terrain(self, fake_dem):
        lines = box_around_polygon(**self._polygon_kwargs(), sample_terrain=True)
        assert len(fake_dem) == 1
        lats, lons = fake_dem[0]
        for fl in lines:
            assert fl.altitude_msl.m_as("meter") == pytest.approx(6000)
            assert fl.altitude_agl.m_as("meter") == pytest.approx(5000)
            assert lats.min() <= min(fl.lat1, fl.lat2)
            assert lats.max() >= max(fl.lat1, fl.lat2)
            assert lons.min() <= min(fl.lon1, fl.lon2)
            assert lons.max() >= max(fl.lon1, fl.lon2)

    def test_mode2_sample_terrain(self):
        lines = box_around_polygon_terrain(**self._polygon_kwargs(), sample_terrain=True)
        assert len(lines) > 0
        for fl in lines:
            assert fl.altitude_msl.m_as("meter") == pytest.approx(6000)
            assert 0 < fl.altitude_agl.m_as("meter") < 6000
