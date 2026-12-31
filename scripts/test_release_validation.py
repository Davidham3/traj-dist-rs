"""Self-contained tests for release wheel matrix validation."""

import pytest
from release_validation import (
    EXPECTED_INTERPRETERS,
    EXPECTED_LABELS,
    classify_platform,
    parse_wheel_filename,
    validate_wheel_coverage,
)

# Deliberately independent of production constants so policy drift is caught.
EXPECTED_RELEASE_TAGS = {
    ("cp310", "cp310"),
    ("cp311", "cp311"),
    ("cp312", "cp312"),
    ("cp313", "cp313"),
    ("cp314", "cp314"),
    ("cp314", "cp314t"),
}


def wheel(python_tag, abi_tag, platform_tag, version="2.1.0", build=None):
    parts = ["traj_dist_rs", version]
    if build is not None:
        parts.append(build)
    parts.extend([python_tag, abi_tag, platform_tag])
    return "-".join(parts) + ".whl"


def full_coverage():
    platforms = [
        "manylinux_2_28_x86_64",
        "manylinux_2_28_aarch64",
        "macosx_11_0_x86_64",
        "macosx_11_0_arm64",
        "win_amd64",
    ]
    keys = []
    for platform in platforms:
        for python_tag, abi_tag in sorted(EXPECTED_RELEASE_TAGS):
            name = wheel(python_tag, abi_tag, platform)
            parsed_py, parsed_abi, parsed_platform = parse_wheel_filename(name, "2.1.0")
            assert (parsed_py, parsed_abi, parsed_platform) == (
                python_tag,
                abi_tag,
                platform,
            )
            keys.append(
                (classify_platform(parsed_platform, name), parsed_py, parsed_abi)
            )
    return keys


def test_release_interpreter_policy_is_pinned():
    assert EXPECTED_INTERPRETERS == EXPECTED_RELEASE_TAGS


def test_complete_matrix_includes_free_threaded_abi_tag():
    keys = full_coverage()
    validate_wheel_coverage(keys)
    assert ("cp314", "cp314t") in EXPECTED_INTERPRETERS
    assert len(keys) == len(EXPECTED_LABELS) * len(EXPECTED_RELEASE_TAGS) == 30


@pytest.mark.parametrize(
    "bad_key",
    [
        ("linux x86_64", "cp310", "cp310"),
        ("Windows AMD64", "cp314", "cp314t"),
    ],
)
def test_missing_expected_wheel_is_rejected(bad_key):
    keys = [key for key in full_coverage() if key != bad_key]
    with pytest.raises(ValueError, match="missing expected"):
        validate_wheel_coverage(keys)


def test_wrong_free_threaded_filename_tags_are_rejected():
    keys = full_coverage()
    assert ("Windows AMD64", "cp314t", "cp314t") not in keys
    keys.append(("Windows AMD64", "cp314t", "cp314t"))
    with pytest.raises(ValueError, match="unexpected coverage"):
        validate_wheel_coverage(keys)


def test_unexpected_and_duplicate_coverage_are_rejected():
    keys = full_coverage()
    with pytest.raises(ValueError, match="duplicate coverage"):
        validate_wheel_coverage(keys + [keys[0]])
    with pytest.raises(ValueError, match="unexpected coverage"):
        validate_wheel_coverage(keys + [("Windows AMD64", "cp314", "cp313")])


@pytest.mark.parametrize(
    "platform_tag",
    [
        "linux_x86_64",
        "musllinux_1_2_x86_64",
        "freebsd_14_0_x86_64",
        "manylinux1_aarch64",
        "manylinux2010_aarch64",
    ],
)
def test_non_release_platforms_are_rejected(platform_tag):
    with pytest.raises(ValueError, match="wheel|platform"):
        classify_platform(platform_tag, "test.whl")


@pytest.mark.parametrize("build", ["debug", ""])
def test_invalid_build_tag_is_rejected(build):
    name = wheel("cp314", "cp314t", "win_amd64", build=build)
    with pytest.raises(ValueError, match="build tag"):
        parse_wheel_filename(name, "2.1.0")


def test_compound_manylinux_platform_tag_is_accepted():
    assert (
        classify_platform("manylinux_2_28_x86_64.manylinux2014_x86_64", "test.whl")
        == "linux x86_64"
    )


def test_build_tag_filename_is_duplicate_coverage():
    name = wheel("cp314", "cp314t", "win_amd64", build="1")
    py, abi, platform = parse_wheel_filename(name, "2.1.0")
    key = (classify_platform(platform, name), py, abi)
    keys = full_coverage()
    with pytest.raises(ValueError, match="duplicate coverage"):
        validate_wheel_coverage(keys + [key])
