# Phase15 fixed-input construction audit

Branch: `phase15-newscenes`, based on `v0.2`. Upstream input commit:
`5da9893a8b46d0de290e17c4ea07ed5957d6716c`.

The final fixed candidate order contains 792, 1080 and 30 candidates for the
three scenes. None pass all construction prerequisites. This is an input and
construction audit; it supplies no held-out method comparison or LM accuracy.
The old sixteen-case H-D3 run is DEVELOPMENT evidence only.

Use Windows, Python3.12.6 and the dependencies pinned in `pyproject.toml`, with
AC connected and at least1.5GiB available memory. Use an existing local upstream
checkout containing the83 files listed in `inputs_manifest.json`. The runner
checks every listed size and SHA256 before copying anything. It does not query
a live scene service or call a language model.

From the repository root, with the project environment already installed:

```powershell
git switch phase15-newscenes
python -m scoop.assets --offline
python examples/phase15/reproduce.py --inputs <local-upstream-checkout> --output <new-output-directory>
```

`--output` must name a directory that does not exist. Original input files and
old outputs remain unchanged. Panda assets must already be present and match
the published checksum manifest; prepare them separately if needed.

The runner builds the unchanged mesh worlds with the pinned Panda, measures
native settlement, and checks the single primitive-based top grasp. It saves
the first fixed2s candidate attempt, then applies the same first-stable policy
to all three scenes: test2s windows starting at2,4,...,60s of continuous physics;
use the original5mm translation,3degree tilt,1mm object-contact tolerance and
original robot-contact exceptions. No mesh, mass, friction or grasp thresholds
are adjusted. A scene that never passes retains its original2s state and its
recorded failure. The same shuffled candidate order is then checked again.

The final verification compares every candidate's identity, canonical task,
disposition and rejection reasons against the recorded cohort. It exits with
an error if they differ. It also preserves the complete native audit and all
stability-window records, including rejected inputs. No planner is called.

For the original scene controls and their effective negative controls:

```powershell
python -m pytest tests -q
```

The phase15 audit adds two adapter tests to the original76 tests. The recorded
full suite passed78 tests; subsequent newline normalization preserved Python
ASTs. H-D3 is an optional development module; it does not replace the default
hybrid implementation.
