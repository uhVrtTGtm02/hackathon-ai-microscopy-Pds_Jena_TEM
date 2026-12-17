"""Build the 15 diffraction templates and the exit-wave inputs from TEM-view at the pinned commit.

python scripts/prepare_assets.py                   downloads TEM-view (sparse) into external/TEM-view
python scripts/prepare_assets.py --temview PATH    uses an existing checkout of that commit

Writes assets/templates/*.f32, assets/exit_wave/wave0.f32 and assets/exit_wave/optics.json.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tem_inverse.config import PART_B, UPSTREAM
from tem_inverse.upstream import RECORDED_NODE, UpstreamError, checkout, replace_dir, require_node, verify

ROOT = Path(__file__).resolve().parents[1]
SPARSE = ["/js/", "/tools/", "/package.json", "/LICENSE"]
EXIT_WAVE_FILES = ("wave0.f32", "optics.json")
MIN_NODE = 20


def build(temview, out, node):
    """Run build_templates.mjs; on failure report what node printed."""
    script = Path(__file__).with_name("build_templates.mjs")
    done = subprocess.run(["node", str(script), str(temview), str(out)], capture_output=True, text=True)
    if done.returncode != 0:
        raise UpstreamError(f"build_templates.mjs failed with Node.js {node}: {done.stderr.strip()[-600:]}")


def install(temview, dest):
    """Build into a temporary folder next to 'dest', verify the templates, then move them into place."""
    node = ".".join(map(str, require_node(MIN_NODE)))
    if not (Path(temview) / "js" / "sim.js").is_file():
        raise UpstreamError(f"{temview} is not a TEM-view checkout: js/sim.js not found")
    dest.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="build-", dir=dest))
    try:
        built = work / "built"
        build(temview, built, node)
        try:
            verify(built, PART_B["templates_sha256"], "the generated templates")
        except UpstreamError as error:
            raise UpstreamError(
                f"{error}. The recorded results used Node.js {RECORDED_NODE}, this run used {node}."
            ) from error
        (work / "templates").mkdir()
        for name in PART_B["templates_sha256"]:
            shutil.move(built / name, work / "templates" / name)
        (work / "exit_wave").mkdir()
        for name in EXIT_WAVE_FILES:
            shutil.move(built / name, work / "exit_wave" / name)
        for part in ("templates", "exit_wave"):
            replace_dir(work / part, dest / part)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--temview", help="existing TEM-view checkout instead of a download")
    parser.add_argument("--dest", default=ROOT / "assets", help="output folder (default assets)")
    parser.add_argument("--external", default=ROOT / "external" / "TEM-view", help="download folder")
    args = parser.parse_args(argv)
    try:
        temview = args.temview or checkout(
            UPSTREAM["temview"]["url"], UPSTREAM["temview"]["commit"], args.external, sparse=SPARSE
        )
        install(Path(temview), Path(args.dest))
    except UpstreamError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"wrote {len(PART_B['templates_sha256'])} templates and the exit-wave inputs to {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
