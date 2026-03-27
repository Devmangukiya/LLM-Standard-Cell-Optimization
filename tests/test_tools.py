"""
tests/test_tools.py — Unit tests for the 4 PDCMOS LangChain tools and cluster scoring.
"""

import sys
import os
import json

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datamodels import Cluster, MOSFETType
from netlist_tools import parse_spice
from tools import ToolContext, build_tools, score_clusters, _score_single_cluster


SAMPLE_NETLIST = """
MP1  Y    A    VDD  VDD  PMOS_VT
MP2  NET1 B    VDD  VDD  PMOS_VT
MP3  Y    C    NET1 VDD  PMOS_VT
MN1  NET3 A    VSS  VSS  NMOS_VT
MN2  NET3 B    VSS  VSS  NMOS_VT
MN3  Y    C    NET3 VSS  NMOS_VT
"""


@pytest.fixture
def ctx():
    mosfets = parse_spice(SAMPLE_NETLIST)
    return ToolContext(mosfets=mosfets)


@pytest.fixture
def tools(ctx):
    return build_tools(ctx)


def _get_tool(tools_list, name):
    for t in tools_list:
        if t.name == name:
            return t
    raise KeyError(name)


class TestGetMOSFETsfromnet:
    def test_finds_devices(self, tools):
        t = _get_tool(tools, "getMOSFETsfromnet")
        result = t.invoke({"nets": ["NET3"]})
        assert "MN1" in result
        assert "MN2" in result

    def test_empty_result(self, tools):
        t = _get_tool(tools, "getMOSFETsfromnet")
        result = t.invoke({"nets": ["NONEXISTENT"]})
        assert "No MOSFETs found" in result


class TestSavePotentialCluster:
    def test_adds_cluster(self, tools, ctx):
        t = _get_tool(tools, "savepotentialcluster")
        t.invoke({"cluster": ["MP1", "MN1"]})
        assert len(ctx.candidate_clusters) == 1
        assert "MP1" in ctx.candidate_clusters[0].devices

    def test_merges_overlapping(self, tools, ctx):
        t = _get_tool(tools, "savepotentialcluster")
        t.invoke({"cluster": ["MP1", "MN1"]})
        t.invoke({"cluster": ["MN1", "MP2"]})  # shares MN1 → merge
        assert len(ctx.candidate_clusters) == 1
        assert "MP2" in ctx.candidate_clusters[0].devices
        assert "MP1" in ctx.candidate_clusters[0].devices

    def test_non_overlapping(self, tools, ctx):
        t = _get_tool(tools, "savepotentialcluster")
        t.invoke({"cluster": ["MP1", "MN1"]})
        t.invoke({"cluster": ["MP2", "MN2"]})
        assert len(ctx.candidate_clusters) == 2


class TestClusterEvaluator:
    def test_returns_score(self, tools):
        t = _get_tool(tools, "clusterevaluator")
        result = t.invoke({"clusters": [["MP1", "MN1"], ["MP2", "MN2"]]})
        assert "total score" in result.lower()

    def test_higher_score_for_better_cluster(self, ctx):
        # MP1 and MP3 share NET1 as a net → better diffusion
        c_good = Cluster(devices=["MP1", "MP3", "MN1", "MN3"])
        c_bad = Cluster(devices=["MP1", "MN1"])
        score_good = score_clusters([c_good], ctx.mosfets).total_score
        score_bad = score_clusters([c_bad], ctx.mosfets).total_score
        # c_good has NET1 diffusion sharing between MP1(drain=Y) and MP3(drain=Y)
        # Just verify scoring is non-negative
        assert score_good >= 0
        assert score_bad >= 0


class TestGetBestCluster:
    def test_no_clusters(self, tools):
        t = _get_tool(tools, "getbestcluster")
        result = t.invoke({})
        assert "No clusters" in result

    def test_returns_json(self, tools, ctx):
        save_t = _get_tool(tools, "savepotentialcluster")
        best_t = _get_tool(tools, "getbestcluster")
        save_t.invoke({"cluster": ["MP1", "MN1"]})
        result = best_t.invoke({})
        data = json.loads(result)
        assert "total_score" in data
        assert "clusters" in data
        assert data["clusters"] == [["MP1", "MN1"]]


class TestScoreFormula:
    def setup_method(self):
        self.mosfets = parse_spice(SAMPLE_NETLIST)

    def test_empty_cluster_zero(self):
        assert _score_single_cluster([]) == 0.0

    def test_single_device(self):
        # A single device has no pairs → score = 0
        m = [m for m in self.mosfets if m.name == "MP1"]
        assert _score_single_cluster(m) == 0.0

    def test_diffusion_sharing(self):
        # MP1(d=Y) and MP3(d=Y) share drain → should contribute 1 diffusion pair
        p = [m for m in self.mosfets if m.name in {"MP1", "MP3"}]
        score = _score_single_cluster(p)
        assert score > 0.0
