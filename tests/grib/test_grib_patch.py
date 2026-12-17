#!/usr/bin/env python3

# (C) Copyright 2020 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import random

import pytest
from grib_fixtures import (
    FL_TYPES,  # noqa: E402
    load_grib_data,  # noqa: E402
)

from earthkit.data.core.order import Patch, Remapping, build_remapping
from earthkit.data.utils.unique import UniqueValuesCollector

# "ensemble.member" is a str, so without the patch "10" sorts before "2"
PATCH = {"ensemble.member": int}
MEMBERS = list(range(51))
MEMBERS_STR_SORTED = sorted(str(m) for m in MEMBERS)


def _shuffled_ens(fl_type):
    ds, _ = load_grib_data("ens_50.grib", fl_type, folder="data")
    assert len(ds) == 51
    indices = list(range(len(ds)))
    random.Random(42).shuffle(indices)
    return ds[indices]


def _members(ds):
    return [f.get("ensemble.member") for f in ds]


def test_grib_patch_is_truthy_without_remapping():
    r = build_remapping(None, PATCH)
    assert isinstance(r, Patch)
    # the JSON content of a patch around an empty remapping is empty ...
    assert r.as_dict() == {}
    # ... but the patch must still be applied
    assert r


@pytest.mark.parametrize(
    "remapping,expected_lists",
    [
        (None, {}),
        ({"pl": "{param}{level}"}, {"pl": ["", "param", "", "level", ""]}),
    ],
)
def test_grib_patch_forwards_lists_and_components(remapping, expected_lists):
    r = build_remapping(remapping, PATCH)
    assert isinstance(r, Patch)
    assert r.lists == expected_lists
    for k in expected_lists:
        assert r.components(k) == ["param", "level"]
    assert r.components("ensemble.member") == []

    # nested patch
    r2 = Patch(r, "param", str.upper)
    assert r2.lists == expected_lists
    for k in expected_lists:
        assert r2.components(k) == ["param", "level"]


@pytest.mark.parametrize("fl_type", FL_TYPES)
def test_grib_patch_order_by(fl_type):
    ds = _shuffled_ens(fl_type)

    r = ds.order_by("ensemble.member")
    assert _members(r) == MEMBERS_STR_SORTED

    r = ds.order_by("ensemble.member", patch=PATCH)
    assert _members(r) == [str(m) for m in MEMBERS]

    r = ds.order_by({"ensemble.member": "descending"}, patch=PATCH)
    assert _members(r) == [str(m) for m in reversed(MEMBERS)]


@pytest.mark.parametrize("fl_type", FL_TYPES)
def test_grib_patch_order_by_with_remapping(fl_type):
    ds = _shuffled_ens(fl_type)

    r = ds.order_by(
        "member_level",
        remapping={"member_level": "{ensemble.member}_{metadata.levelist}"},
        patch={"member_level": lambda x: int(x.split("_")[0])},
    )
    assert _members(r) == [str(m) for m in MEMBERS]


@pytest.mark.parametrize("fl_type", FL_TYPES)
def test_grib_patch_sel(fl_type):
    ds = _shuffled_ens(fl_type)

    r = ds.sel({"ensemble.member": [3, 12]}, remapping=build_remapping(None, PATCH))
    assert sorted(_members(r), key=int) == ["3", "12"]


@pytest.mark.parametrize("fl_type", FL_TYPES)
def test_grib_patch_unique(fl_type):
    ds = _shuffled_ens(fl_type)

    r = ds.unique("ensemble.member", sort=True, patch=PATCH)
    assert r == {"ensemble.member": tuple(MEMBERS)}

    r = ds.unique(
        "member_level",
        sort=True,
        remapping={"member_level": "{ensemble.member}_{metadata.levelist}"},
        patch={"member_level": lambda x: int(x.split("_")[0])},
    )
    assert r == {"member_level": tuple(MEMBERS)}


@pytest.mark.parametrize("fl_type", FL_TYPES)
@pytest.mark.parametrize("cache", [True, False])
def test_grib_patch_unique_cache(fl_type, cache):
    # patched and unpatched calls must not see each other's values, in any order
    ds = _shuffled_ens(fl_type)
    ref_patched = {"ensemble.member": tuple(MEMBERS)}
    ref_unpatched = {"ensemble.member": tuple(MEMBERS_STR_SORTED)}

    assert ds.unique("ensemble.member", sort=True, cache=cache) == ref_unpatched
    assert ds.unique("ensemble.member", sort=True, patch=PATCH, cache=cache) == ref_patched
    assert ds.unique("ensemble.member", sort=True, cache=cache) == ref_unpatched
    assert ds.unique("ensemble.member", sort=True, patch=PATCH, cache=cache) == ref_patched


def test_grib_patch_unique_collector_bypasses_cache():
    ds = _shuffled_ens("file")

    collector = UniqueValuesCollector(cache=True)
    # simulate a cache already filled by an unpatched call
    collector._cache._index["ensemble.member"] = ("cached",)

    r = collector.collect(ds, "ensemble.member", sort=True, patch=PATCH)
    assert r == {"ensemble.member": tuple(MEMBERS)}

    r = collector.collect(ds, "ensemble.member", sort=True, remapping=Remapping({}), patch=PATCH)
    assert r == {"ensemble.member": tuple(MEMBERS)}

    # the cached value is left untouched and still used for unpatched calls
    r = collector.collect(ds, "ensemble.member", sort=True)
    assert r == {"ensemble.member": ("cached",)}


@pytest.mark.parametrize("fl_type", FL_TYPES)
def test_grib_patch_to_cube(fl_type):
    ds = _shuffled_ens(fl_type)

    cube = ds.to_cube("ensemble.member", patch=PATCH)
    assert cube.user_coords == {"ensemble.member": tuple(MEMBERS)}
    assert cube.user_shape == (51,)
    assert [cube[i].get("ensemble.member") for i in range(51)] == [str(m) for m in MEMBERS]


@pytest.mark.parametrize("fl_type", FL_TYPES)
@pytest.mark.parametrize("lazy_load", [True, False])
def test_grib_patch_to_xarray_fill_metadata(fl_type, lazy_load):
    pytest.importorskip("xarray")
    ds, _ = load_grib_data("ens_50.grib", fl_type, folder="data")

    # fill_metadata creates a patch without a remapping
    r = ds[:4].to_xarray(
        profile="mars",
        ensure_dims="member",
        fill_metadata={"metadata.number": 99},
        lazy_load=lazy_load,
    )
    assert list(r["member"].values) == [1, 2, 3, 4]
