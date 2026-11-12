"""Run the experimental hybrid on an initialized task with authored cached preferences."""


from scoop._io import read
from scoop.cli import main
from scoop.paths import REPO

fixture = REPO / "tests/fixtures"
record = read(fixture / "language/I01.json")
if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "run",
                "--method",
                "hybrid",
                "--scene",
                str(fixture / "example_graph"),
                "--instruction",
                record["instruction"],
                "--cache",
                str(fixture / "language/I01.json"),
                "--task",
                str(fixture / "regression/I01/spec.json"),
                "--seed",
                "20261110",
                "--preference",
                "a bit faster",
                "--preference-cache",
                str(REPO / "examples/faster.json"),
            ]
        )
    )
