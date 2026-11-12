# Third-party sources

| Component | Source and pin | Included scope |
| --- | --- | --- |
| opensplat3d | `koyo-8144/opensplat3d`, `301c71cfa69ab5cb1727e28c7139cd1356bd101c` | Private Git submodule; offline query/rule code and exported scene assets. |
| GeoPF | `YuheGong/GeoPF-Infusing-Geometry-into-Potential-Fields-for-Reactive-Planning-in-Non-trivial-Environments`, `579467d6855b420d759208caead716870040237c` | Public Git submodule; numerical port is under `scoop/baselines/geopf`. |
| GELATO | Frozen original repository snapshot recorded in `gelato/SOURCE.json` | Seven imported source files, byte-identical to that snapshot. |
| Panda | MuJoCo Menagerie `b0655057a9df2abe39ea7fc989914ba6f248301c` | Downloaded by `python -m scoop.assets`; original Apache-2.0 license at the pinned upstream source. |

The GELATO closure retains its original module definitions. SCOOP uses its numerical fields and coefficient functions and does not instantiate its legacy language clients. The default language backend is the Codex CLI adapter.

`large_files.json` lists unchanged files larger than the repository limit inside the pinned submodules. SCOOP history stores submodule pointers; meshes are prepared under ignored `data/`. New first-party blobs and the copied GELATO closure pass the same release scan.
