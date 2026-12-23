"""Compare TestPyPI with the approved CI archives and install only the verified wheel."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen


def check_testpypi(directory: Path) -> None:
    (wheel,) = directory.glob("caliphflow-*.whl")
    version = wheel.name.split("-")[1]
    source = directory / f"caliphflow-{version}.tar.gz"
    expected = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (wheel, source)
    }
    url = f"https://test.pypi.org/pypi/caliphflow/{version}/json"
    # The two files may take a few seconds to become visible on the index.
    for attempt in range(12):
        try:
            with urlopen(url, timeout=15) as response:
                release = json.load(response)
        except HTTPError as error:
            if error.code != 404:
                raise
        else:
            published = {f["filename"]: f["digests"]["sha256"] for f in release["urls"]}
            if published == expected:
                break
            if any(expected.get(name) != digest for name, digest in published.items()):
                raise ValueError("TestPyPI files differ from the verified CI artifacts")
        if attempt < 11:
            time.sleep(5)
    else:
        raise RuntimeError("Both distributions have not appeared on TestPyPI")

    for filename, digest in expected.items():
        print(f"- `{filename}` SHA-256 `{digest}`", flush=True)
    requirement = f"caliphflow=={version} --hash=sha256:{expected[wheel.name]}\n"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--no-deps",
            "--only-binary=:all:",
            "--require-hashes",
            "--index-url",
            "https://test.pypi.org/simple/",
            "-r",
            "/dev/stdin",
        ],
        input=requirement,
        text=True,
        check=True,
        stdout=sys.stderr,
    )


if __name__ == "__main__":
    check_testpypi(Path(sys.argv[1]))
