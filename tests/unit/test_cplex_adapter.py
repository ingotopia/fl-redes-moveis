"""CPLEX adapter of Eq. (40) and the runtime/licence check.

The pure parts (the data handed to CPLEX, error classification, discovery of
the CPLEX Optimization Studio installation) run everywhere. Tests marked
``requires_cplex`` need the ``cplex`` Python module and are skipped without it;
in the official WSL2 environment they also confirm that the module is the full
runtime and not the Community Edition from PyPI.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os

import numpy as np
import pytest

from fl_downlink import cplex_runtime as cr
from fl_downlink import ofdma_milp as om


def tiny():
    return om.Eq40Instance(
        tau_s=0.01, rates_bps=(10_000.0, 20_000.0), snr_thresholds=(1.0, 4.0),
        gains=(((1.0, 0.5), (2.0, 1.0)), ((1.0, 1.0), (0.0, 0.5))), noise_power_w=1.0, harvest_j=(0.05, 0.02),
        battery_capacity_j=0.1, initial_battery_j=0.0, packet_size_bits=100.0, arrivals=((1, 2), (2, 0)),
        buffer_capacity=(2, 3), initial_queue=(1, 0),
    )


# ---------------------------------------------------------------------------
# Data handed to CPLEX (no CPLEX needed)
# ---------------------------------------------------------------------------


def test_payload_reproduces_the_model_exactly():
    model = om.build_eq40_model(tiny())
    p = om.cplex_payload(model)
    assert len(p["obj"]) == len(p["lb"]) == len(p["ub"]) == len(p["types"]) == len(p["names"]) == model.n_variables
    assert len(p["rows"]) == len(p["senses"]) == len(p["rhs"]) == len(p["row_names"]) == model.n_constraints
    assert p["names"] == list(model.col_names) and p["row_names"] == list(model.row_names)
    assert p["types"].count("B") == model.n_binary
    assert p["types"].count("I") == model.n_general_integer
    assert p["types"].count("C") == model.n_continuous
    np.testing.assert_array_equal(p["obj"], model.objective)
    assert max(p["ub"]) == om.CPLEX_INFINITY  # s and d have no upper bound
    # Every row is rebuilt from the sparse pairs and compared with the matrix.
    dense = model.matrix.toarray()
    for k, (ind, val) in enumerate(p["rows"]):
        row = np.zeros(model.n_variables)
        row[ind] = val
        np.testing.assert_array_equal(row, dense[k])
        sense, rhs = p["senses"][k], p["rhs"][k]
        lower, upper = model.row_lower[k], model.row_upper[k]
        if sense == "E":
            assert lower == upper == rhs
        elif sense == "L":
            assert lower == -np.inf and upper == rhs
        else:
            assert sense == "G" and upper == np.inf and lower == rhs


def test_payload_senses_follow_the_equations():
    model = om.build_eq40_model(tiny())
    p = om.cplex_payload(model)
    sense = dict(zip(p["row_names"], p["senses"]))
    assert sense["40e[i=1,j=1]"] == "E" and sense["40l[i=2]"] == "E"
    assert sense["40c[i=1,j=1]"] == "L" and sense["40f.upper[i=1,j=1]"] == "L"
    assert sense["40g[i=2,j=1]"] == "G" and sense["40f.lower[i=1,j=1]"] == "G" and sense["40k.lower[i=1]"] == "G"


def test_payload_rejects_two_sided_rows():
    model = om.build_eq40_model(tiny())
    lower = model.row_lower.copy()
    upper = model.row_upper.copy()
    k = model.row_names.index("40c[i=1,j=1]")
    lower[k] = -5.0  # both sides finite and different
    broken = dataclasses.replace(model, row_lower=lower, row_upper=upper)
    with pytest.raises(ValueError, match="two-sided"):
        om.cplex_payload(broken)


# ---------------------------------------------------------------------------
# Runtime and licence helpers (no CPLEX needed)
# ---------------------------------------------------------------------------


class _FakeCplexError(Exception):
    pass


@pytest.mark.parametrize(
    "args, expected",
    [
        (("CPLEX Error  1016: Community Edition. Problem size limits exceeded. Purchase at "
          "http://ibm.biz/error1016.", None, 1016), "community_edition_limit"),
        (("CPLEX Error  1016: Community Edition. Problem size limits exceeded.",), "community_edition_limit"),
        (("CPLEX Error 32201: ilm: CPLEX: no license found.", None, 32201), "licence_error"),
        (("CPLEX Error  1217: No solution exists.", None, 1217), "other"),
    ],
)
def test_cplex_errors_are_classified(args, expected):
    assert cr.classify_cplex_error(_FakeCplexError(*args)) == expected


def test_probe_dimensions_exceed_the_community_edition_limits():
    n_vars, n_rows = cr.probe_dimensions()
    assert n_vars > cr.COMMUNITY_EDITION_LIMIT and n_rows > cr.COMMUNITY_EDITION_LIMIT


def test_cos_installations_are_found_from_env_and_default_paths(tmp_path, monkeypatch):
    home_cos = tmp_path / "home" / "ibm" / "ILOG" / "CPLEX_Studio2220"
    (home_cos / "cplex" / "bin" / "x86-64_linux").mkdir(parents=True)
    env_cos = tmp_path / "elsewhere" / "CPLEX_Studio2220"
    (env_cos / "cplex").mkdir(parents=True)
    monkeypatch.setenv("CPLEX_STUDIO_DIR2220", str(env_cos))
    found = cr.find_cos_installations(home=tmp_path / "home", system_roots=(tmp_path / "opt",))
    assert home_cos in found and env_cos in found
    assert all((path / "cplex").is_dir() for path in found)


def test_installation_is_found_from_path_whatever_its_name(tmp_path, monkeypatch):
    # The installer accepts any directory name (for example ~/CPLEX); PATH often points to it.
    cos = tmp_path / "CPLEX"
    bin_dir = cos / "cplex" / "bin" / "x86-64_linux"
    bin_dir.mkdir(parents=True)
    checker = bin_dir / "cpxchecklic"
    checker.write_text("#!/bin/sh\n")
    checker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin")
    monkeypatch.setenv("LD_LIBRARY_PATH", str(bin_dir))
    for key in [k for k in os.environ if k.startswith("CPLEX_STUDIO_DIR")]:
        monkeypatch.delenv(key)
    found = cr.find_cos_installations(home=tmp_path / "no-home", system_roots=())
    assert found == [cos]


def test_licence_environment_is_recorded_without_secrets(tmp_path, monkeypatch):
    bin_dir = tmp_path / "CPLEX" / "cplex" / "bin" / "x86-64_linux"
    bin_dir.mkdir(parents=True)
    checker = bin_dir / "cpxchecklic"
    checker.write_text("#!/bin/sh\n")
    checker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}/usr/bin")
    monkeypatch.setenv("LD_LIBRARY_PATH", f"/usr/lib{os.pathsep}{bin_dir}")
    monkeypatch.setenv("CPLEX_STUDIO_DIR2220", str(tmp_path / "CPLEX"))
    monkeypatch.setenv("CPLEX_SECRET_TOKEN", "do-not-record")
    env = cr.licence_environment()
    assert env["path_entries"] == [str(bin_dir)]
    assert env["ld_library_path_entries"] == [str(bin_dir)]
    assert env["which"]["cpxchecklic"] == str(checker)
    assert env["cplex_variables"]["CPLEX_STUDIO_DIR2220"] == str(tmp_path / "CPLEX")
    assert env["cplex_variables"]["CPLEX_SECRET_TOKEN"] == "<set>"
    monkeypatch.setattr(cr, "cplex_available", lambda: False)
    assert cr.runtime_report(run_probe=False, cos_dirs=())["licence_environment"]["path_entries"] == [str(bin_dir)]


def test_shared_libraries_are_hashed_and_matched(tmp_path):
    package = tmp_path / "site-packages" / "cplex" / "_internal"
    cos = tmp_path / "cos" / "cplex" / "bin" / "x86-64_linux"
    package.mkdir(parents=True)
    cos.mkdir(parents=True)
    (package / "libcplex2220.so").write_bytes(b"same-binary")
    (package / "py311_cplex.so").write_bytes(b"wrapper")
    (cos / "libcplex2220.so").write_bytes(b"same-binary")
    (cos / "libother.so.1").write_bytes(b"different")
    (cos / "readme.txt").write_text("not a library")
    pkg_libs = cr.shared_libraries(tmp_path / "site-packages" / "cplex")
    cos_libs = cr.shared_libraries(tmp_path / "cos")
    assert {lib["name"] for lib in pkg_libs} == {"libcplex2220.so", "py311_cplex.so"}
    assert {lib["name"] for lib in cos_libs} == {"libcplex2220.so", "libother.so.1"}
    digest = hashlib.sha256(b"same-binary").hexdigest()
    matches = cr.matching_libraries(pkg_libs, cos_libs)
    assert [m["sha256"] for m in matches] == [digest]


def test_runtime_report_without_the_cplex_module(monkeypatch):
    monkeypatch.setattr(cr, "cplex_available", lambda: False)
    report = cr.runtime_report(run_probe=True, cos_dirs=())
    assert report["verdict"] == "not_installed"
    assert report["cplex_module"] is None
    assert "pip install" in report["advice"]


def test_verdict_rules():
    assert cr.verdict_from_probe({"solved": True, "objective_ok": True}) == "full_edition"
    assert cr.verdict_from_probe({"solved": False, "error_kind": "community_edition_limit"}) == "community_edition"
    assert cr.verdict_from_probe({"solved": False, "error_kind": "licence_error"}) == "licence_error"
    assert cr.verdict_from_probe({"solved": False, "error_kind": "other"}) == "unknown"
    assert cr.verdict_from_probe(None) == "not_tested"


# ---------------------------------------------------------------------------
# Adapter data flow with a stand-in for the CPLEX API (see _fake_cplex.py)
# ---------------------------------------------------------------------------


def test_adapter_round_trip_with_the_stand_in(monkeypatch, tmp_path):
    import _fake_cplex

    _fake_cplex.install(monkeypatch)
    inst = tiny()
    model = om.build_eq40_model(inst)
    log = tmp_path / "cplex.log"
    lp = tmp_path / "model.lp"
    record = om.solve_cplex(model, time_limit_s=30.0, mip_rel_gap=0.0, threads=1, seed=7, workmem_mb=1024,
                            node_file=3, log_path=str(log), lp_path=str(lp))
    assert record.status == "optimal" and record.objective == pytest.approx(2.0)
    assert om.verify_solution(inst, record.solution).ok
    assert record.extra["cplex_reported_sizes"]["n_variables"] == model.n_variables
    assert record.extra["cplex_reported_sizes"]["n_constraints"] == model.n_constraints
    assert record.extra["cplex_reported_sizes"]["n_binary"] == model.n_binary
    assert record.extra["cplex_reported_sizes"]["problem_type"] == "MILP"
    effective = record.settings["effective"]
    assert effective["timelimit"] == 30.0 and effective["mipgap"] == 0.0 and effective["threads"] == 1
    assert effective["parallel"] == 1 and effective["randomseed"] == 7 and effective["node_file"] == 3
    assert record.licence["edition"].startswith("not determined")
    assert log.exists() and lp.exists()
    assert record.to_dict()["licence"]["edition"] == record.licence["edition"]


def test_adapter_sets_the_deterministic_time_limit_only_when_asked(monkeypatch):
    """``dettimelimit`` (ticks) keeps an interrupted solve reproducible; the default stays CPLEX's."""

    import _fake_cplex

    _fake_cplex.install(monkeypatch)
    model = om.build_eq40_model(tiny())
    default = om.solve_cplex(model, threads=1, seed=7)
    limited = om.solve_cplex(model, threads=1, seed=7, det_time_limit_ticks=14_000.0)
    assert default.settings["det_time_limit_ticks"] is None
    assert default.settings["effective"]["dettimelimit"] == pytest.approx(1e75)
    assert limited.settings["det_time_limit_ticks"] == 14_000.0
    assert limited.settings["effective"]["dettimelimit"] == pytest.approx(14_000.0)
    assert limited.objective == default.objective


def test_adapter_records_the_community_edition_limit(monkeypatch):
    import _fake_cplex

    _fake_cplex.install(monkeypatch, community_limit=cr.COMMUNITY_EDITION_LIMIT)
    rng = np.random.default_rng(3)
    T, N, J = 4, 10, 6  # with 4 MCSs: 960 + 96 + 8 = 1,064 variables
    inst = om.Eq40Instance(
        tau_s=0.01, rates_bps=(10_000.0, 20_000.0, 30_000.0, 40_000.0), snr_thresholds=(0.5, 1.0, 2.0, 4.0),
        gains=rng.uniform(0.5, 2.0, (T, N, J)), noise_power_w=1.0, harvest_j=np.full(T, 0.05),
        battery_capacity_j=0.1, initial_battery_j=0.0, packet_size_bits=100.0, arrivals=rng.integers(0, 3, (T, J)),
        buffer_capacity=np.full(J, 3), initial_queue=np.zeros(J),
    )
    model = om.build_eq40_model(inst)
    assert model.n_variables > cr.COMMUNITY_EDITION_LIMIT
    record = om.solve_cplex(model)
    assert record.status == "community_edition_limit"
    assert record.licence["edition"] == "community" and record.solution is None
    assert "1016" in record.raw_status


@pytest.mark.parametrize("limit, verdict", [(None, "full_edition"), (1000, "community_edition")])
def test_size_probe_with_the_stand_in(monkeypatch, limit, verdict):
    import _fake_cplex

    _fake_cplex.install(monkeypatch, community_limit=limit)
    probe = cr.size_probe(time_limit_s=30.0)
    assert probe["n_variables"] > 1000 and probe["n_constraints"] > 1000
    assert cr.verdict_from_probe(probe) == verdict
    if verdict == "full_edition":
        assert probe["objective"] == probe["expected_objective"] == 750


# ---------------------------------------------------------------------------
# With CPLEX (official WSL2 environment)
# ---------------------------------------------------------------------------


@pytest.mark.requires_cplex
def test_cplex_module_is_the_full_runtime_not_the_community_edition():
    report = cr.runtime_report(run_probe=True)
    assert report["verdict"] == "full_edition", (
        f"CPLEX verdict: {report['verdict']}. {report['advice']}")


@pytest.mark.requires_cplex
@pytest.mark.parametrize("seed", range(10))
def test_cplex_agrees_with_highs_and_enumeration(seed):
    from test_ofdma_milp import random_instance

    inst = random_instance(np.random.default_rng(seed))
    model = om.build_eq40_model(inst)
    record = om.solve_cplex(model, mip_rel_gap=0.0, threads=1, seed=1)
    assert record.status in {"optimal", "optimal_tolerance"}
    value, _ = om.brute_force_optimum(inst)
    assert record.objective == pytest.approx(value, abs=1e-6)
    assert record.objective == pytest.approx(om.solve_highs(model).objective, abs=1e-6)
    assert om.verify_solution(inst, record.solution).ok
    assert record.solver_version and record.settings["threads"] == 1


@pytest.mark.requires_cplex
def test_cplex_record_reports_sizes_and_settings():
    model = om.build_eq40_model(tiny())
    record = om.solve_cplex(model, time_limit_s=30.0, mip_rel_gap=0.0, threads=1, seed=7)
    assert record.n_variables == model.n_variables and record.n_constraints == model.n_constraints
    reported = record.extra["cplex_reported_sizes"]
    assert reported["n_variables"] == model.n_variables
    assert reported["n_constraints"] == model.n_constraints
    assert record.settings["effective"]["timelimit"] == pytest.approx(30.0)
    assert record.settings["effective"]["randomseed"] == 7
    assert record.objective == pytest.approx(2.0)
