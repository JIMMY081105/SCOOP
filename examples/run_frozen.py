"""Run the complete frozen example with cached language and newly planned execution."""

from scoop.cli import main

if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                "run",
                "--scene",
                "tests/fixtures/example_graph",
                "--instruction",
                "Move the green can next to the magazine, without passing over the power drill.",
                "--method",
                "scoop",
                "--task",
                "tests/fixtures/regression/I01/spec.json",
                "--cache",
                "tests/fixtures/language/I01.json",
            ]
        )
    )
