"""Shared release wheel-matrix validation (pure standard library)."""

import re

EXPECTED_INTERPRETERS = {
    # cibuildwheel uses cp314t as a build identifier, but free-threaded
    # CPython 3.14 wheels use interpreter tag cp314 and ABI tag cp314t.
    ("cp310", "cp310"),
    ("cp311", "cp311"),
    ("cp312", "cp312"),
    ("cp313", "cp313"),
    ("cp314", "cp314"),
    ("cp314", "cp314t"),
}

EXPECTED_LABELS = (
    "linux x86_64",
    "linux aarch64",
    "macOS x86_64",
    "macOS arm64",
    "Windows AMD64",
)

_MANYLINUX_X86_ONLY_RE = re.compile(r"^manylinux(?:1|2010)_x86_64$")
_MANYLINUX_RE = re.compile(r"^(?:manylinux2014|manylinux_\d+_\d+)_(?:x86_64|aarch64)$")
_MACOS_RE = re.compile(r"^macosx_\d+_\d+_(?:x86_64|arm64)$")
_PLAIN_LINUX_RE = re.compile(r"^linux_")
_MUSLLINUX_RE = re.compile(r"^musllinux_")


def parse_wheel_filename(filename, expected_version, wheel_project="traj_dist_rs"):
    if not filename.endswith(".whl"):
        raise ValueError(f"Invalid wheel filename: {filename}")
    parts = filename[:-4].split("-")
    if len(parts) == 6:
        wheel_name, wheel_version, build, python_tag, abi_tag, platform_tag = parts
        if re.match(r"^[0-9]", build) is None:
            raise ValueError(f"Invalid wheel build tag in {filename!r}")
    elif len(parts) == 5:
        wheel_name, wheel_version, python_tag, abi_tag, platform_tag = parts
    else:
        raise ValueError(f"Invalid wheel filename: {filename}")
    if wheel_name != wheel_project or wheel_version != expected_version:
        raise ValueError(
            f"Wheel filename {filename!r} does not match "
            f"{wheel_project}-{expected_version}-...whl"
        )
    return python_tag, abi_tag, platform_tag


def classify_platform(platform_tag, wheel_name="<wheel>"):
    labels = set()
    for component in platform_tag.split("."):
        if not component or _PLAIN_LINUX_RE.match(component):
            raise ValueError(
                f"{wheel_name}: non-portable plain linux wheel tag "
                f"{component!r} is not allowed for release"
            )
        if _MUSLLINUX_RE.match(component):
            raise ValueError(
                f"{wheel_name}: unexpected musllinux wheel tag {component!r}"
            )
        if _MANYLINUX_X86_ONLY_RE.match(component):
            labels.add("linux x86_64")
        elif _MANYLINUX_RE.match(component):
            labels.add(
                "linux x86_64" if component.endswith("_x86_64") else "linux aarch64"
            )
        elif _MACOS_RE.match(component):
            labels.add(
                "macOS x86_64" if component.endswith("_x86_64") else "macOS arm64"
            )
        elif component == "win_amd64":
            labels.add("Windows AMD64")
        else:
            raise ValueError(f"{wheel_name}: unexpected platform tag {component!r}")
    if len(labels) != 1:
        raise ValueError(f"{wheel_name}: ambiguous platform tag {platform_tag!r}")
    return next(iter(labels))


def validate_wheel_coverage(observed):
    counts = {}
    for key in observed:
        counts[key] = counts.get(key, 0) + 1
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    expected = {
        (label, python_tag, abi_tag)
        for label in EXPECTED_LABELS
        for python_tag, abi_tag in EXPECTED_INTERPRETERS
    }
    actual = set(counts)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing:
        raise ValueError(
            "Candidate wheels are missing expected interpreter/platform coverage: "
            f"{missing}"
        )
    if duplicates:
        raise ValueError(
            f"Candidate wheels duplicate coverage combinations: {duplicates}"
        )
    if unexpected:
        raise ValueError(
            f"Candidate wheels contain unexpected coverage combinations: {unexpected}"
        )
