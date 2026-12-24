import pytest

from hiervulex.data.records import AffectedProduct, Installed
from hiervulex.data.sources import affected_products, cvss_metric, normalise_name, primary_cwe
from hiervulex.data.versions import FULL, NONE, PARTIAL, match_strength, version_key


def product(version="*", **bounds):
    empty = dict.fromkeys(("start_including", "start_excluding", "end_including", "end_excluding"))
    return AffectedProduct(vendor="acme", product="server", version=version, **{**empty, **bounds})


@pytest.mark.parametrize("installed,affected,expected", [
    ("2.4.1", product(), FULL),
    ("2.4.1", product(start_including="2.4", end_excluding="2.4.2"), FULL),
    ("2.4.2", product(start_including="2.4", end_excluding="2.4.2"), NONE),
    ("2.4.10", product(end_including="2.4.9"), NONE),
    ("2.4.0", product(version="2.4"), FULL),
    (None, product(end_including="2.4.9"), PARTIAL),
    ("2.4.1", product(version="-"), PARTIAL)])
def test_software_match(installed, affected, expected):
    assert match_strength(Installed("acme", "server", installed), affected) == expected


def test_other_product_never_matches():
    assert match_strength(Installed("acme", "client", "1.0"), product()) == NONE


def test_version_order():
    ordered = ["1.0-alpha", "1.0b2", "1.0-rc1", "1.0", "1.0.1", "1.0.1a", "1.0.1b", "1.0.2", "1.2", "1.10", "2.0"]
    assert sorted(ordered, key=version_key) == ordered
    assert version_key("1.2.0") == version_key("1.2")


def test_names_share_one_form():
    assert normalise_name("Log4j Core") == normalise_name("log4j-core") == normalise_name("log4j_core")


def test_nvd_fields():
    cve = {
        "metrics": {"cvssMetricV31": [
            {"source": "vendor", "type": "Secondary", "cvssData": {"baseScore": 5.0, "vectorString": "A"}},
            {"source": "nvd@nist.gov", "type": "Primary", "cvssData": {"baseScore": 9.8, "vectorString": "B"}}]},
        "weaknesses": [{"type": "Secondary", "description": [{"value": "CWE-20"}]},
                       {"type": "Primary", "description": [{"value": "NVD-CWE-noinfo"}]}],
        "configurations": [{"nodes": [{"cpeMatch": [
            {"vulnerable": True, "criteria": r"cpe:2.3:a:acme:big\:server:1.0:*:*:*:*:*:*:*"},
            {"vulnerable": False, "criteria": "cpe:2.3:o:acme:os:-:*:*:*:*:*:*:*"}]}]}]}
    assert cvss_metric(cve, "3.1") == (9.8, "B")
    assert primary_cwe(cve, {"NVD-CWE-noinfo"}) == "CWE-20"
    found = affected_products(cve)
    assert len(found) == 1 and found[0].vendor == "acme" and found[0].version == "1.0"
