"""
tests/test_netlist.py — Unit tests for the SPICE parser and net query helpers.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datamodels import MOSFETType
from netlist_tools import parse_spice, get_mosfets_from_net, mosfets_to_text

SAMPLE_NETLIST = """
* OA333X1 test netlist
.SUBCKT OA333X1 A B Y VDD VSS
MP1  Y    A    VDD  VDD  PMOS_VT W=200n L=18n
MP2  NET1 B    VDD  VDD  PMOS_VT W=200n L=18n
MN1  NET3 A    VSS  VSS  NMOS_VT W=100n L=18n
MN2  Y    B    NET3 VSS  NMOS_VT W=100n L=18n
.ENDS OA333X1
"""


class TestParseSpice:
    def test_count(self):
        mosfets = parse_spice(SAMPLE_NETLIST)
        assert len(mosfets) == 4

    def test_names(self):
        mosfets = parse_spice(SAMPLE_NETLIST)
        names = {m.name for m in mosfets}
        assert names == {"MP1", "MP2", "MN1", "MN2"}

    def test_pmos_detection(self):
        mosfets = parse_spice(SAMPLE_NETLIST)
        for m in mosfets:
            if m.name.startswith("MP"):
                assert m.device_type == MOSFETType.PMOS
            else:
                assert m.device_type == MOSFETType.NMOS

    def test_terminals(self):
        mosfets = parse_spice(SAMPLE_NETLIST)
        mp1 = next(m for m in mosfets if m.name == "MP1")
        assert mp1.drain == "Y"
        assert mp1.gate == "A"
        assert mp1.source == "VDD"

    def test_empty_netlist(self):
        assert parse_spice("") == []
        assert parse_spice("* comment only\n.SUBCKT X\n.ENDS") == []


class TestGetMOSFETsFromNet:
    def setup_method(self):
        self.mosfets = parse_spice(SAMPLE_NETLIST)

    def test_single_net(self):
        result = get_mosfets_from_net(["NET1"], self.mosfets)
        names = {m.name for m in result}
        assert "MP2" in names

    def test_multiple_nets(self):
        result = get_mosfets_from_net(["NET3", "NET1"], self.mosfets)
        names = {m.name for m in result}
        assert "MN1" in names  # connected via source=NET3
        assert "MN2" in names  # connected via drain=NET3
        assert "MP2" in names  # connected via drain=NET1

    def test_power_net(self):
        result = get_mosfets_from_net(["VDD"], self.mosfets)
        # MP1 and MP2 have source=VDD
        names = {m.name for m in result}
        assert "MP1" in names
        assert "MP2" in names

    def test_nonexistent_net(self):
        result = get_mosfets_from_net(["DOESNOTEXIST"], self.mosfets)
        assert result == []

    def test_case_insensitive(self):
        result_upper = get_mosfets_from_net(["NET1"], self.mosfets)
        result_lower = get_mosfets_from_net(["net1"], self.mosfets)
        assert {m.name for m in result_upper} == {m.name for m in result_lower}

    def test_no_duplicates(self):
        result = get_mosfets_from_net(["Y", "A"], self.mosfets)
        names = [m.name for m in result]
        assert len(names) == len(set(names))


class TestMOSFETsToText:
    def test_empty(self):
        assert mosfets_to_text([]) == "(none)"

    def test_non_empty(self):
        mosfets = parse_spice(SAMPLE_NETLIST)
        text = mosfets_to_text(mosfets)
        assert "MP1" in text
        assert "Name" in text  # header
