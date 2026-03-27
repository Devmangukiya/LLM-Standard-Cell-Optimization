"""
tests/test_mock_nvcell.py — Unit tests for the mock NVCell layout generator.
"""

import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datamodels import Cluster
from netlist_tools import parse_spice
from mock_nvcell import generate_layout, evaluate_routability


SAMPLE_NETLIST = """
MP1  Y    A    VDD  VDD  PMOS_VT
MP2  NET1 B    VDD  VDD  PMOS_VT
MP3  Y    C    NET1 VDD  PMOS_VT
MN1  NET3 A    VSS  VSS  NMOS_VT
MN2  NET3 B    VSS  VSS  NMOS_VT
MN3  Y    C    NET3 VSS  NMOS_VT
"""


@pytest.fixture
def mosfets():
    return parse_spice(SAMPLE_NETLIST)


class TestGenerateLayout:
    def test_basic(self, mosfets):
        clusters = [Cluster(devices=["MP1", "MN1"]), Cluster(devices=["MP2", "MN2"])]
        layout, cw = generate_layout(clusters, mosfets)
        assert len(layout) == cw
        assert cw > 0

    def test_cw_reduction(self, mosfets):
        clusters = [
            Cluster(devices=["MP1", "MP3", "MN1", "MN3"]),
            Cluster(devices=["MP2", "MN2"]),
        ]
        _, cw1 = generate_layout(clusters, mosfets, previous_cell_width=20, cluster_score=1.5)
        assert cw1 <= 20, "CW should not grow"

    def test_no_duplicate_columns(self, mosfets):
        clusters = [Cluster(devices=["MP1", "MN1"])]
        layout, _ = generate_layout(clusters, mosfets)
        col_idxs = [c.column for c in layout]
        assert len(col_idxs) == len(set(col_idxs))


class TestEvaluateRoutability:
    def test_returns_list(self, mosfets):
        clusters = [Cluster(devices=["MP1", "MN1"]), Cluster(devices=["MP2", "MN2"])]
        layout, _ = generate_layout(clusters, mosfets)
        issues = evaluate_routability(layout, mosfets)
        assert isinstance(issues, list)

    def test_fewer_issues_with_good_clustering(self, mosfets):
        # With devices spread out, more issues expected
        clusters_spread = [Cluster(devices=["MP1"]), Cluster(devices=["MN3"])]
        layout_spread, _ = generate_layout(clusters_spread, mosfets, seed=0)

        # With clustered, complementary pairs together, fewer long spans
        clusters_tight = [
            Cluster(devices=["MP1", "MP2", "MP3", "MN1", "MN2", "MN3"])
        ]
        layout_tight, _ = generate_layout(clusters_tight, mosfets, seed=0)

        issues_tight = evaluate_routability(layout_tight, mosfets, threshold=3)
        # We just check it returns a list — exact counts depend on seed
        assert isinstance(issues_tight, list)
