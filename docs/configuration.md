# Configuration provenance

`scoop/config.py` centralizes the registered planner/gate margins, hard-language values and original GeoPF/full-arm parameter dataclasses. Their values and numerical evaluation order are preserved. The source snapshot is the old repository's `phase13-semantic24` branch at `c673dda59ddb93a11cda82b40304c790ed747987`.

| Configuration group | Frozen source path | Source SHA256 |
| --- | --- | --- |
| Home joints | `sim/generate.py` | `ac7f5b436f75a558d212fccae84e1a6855d6726fbb70f5d042b1af6eddd84ba7` |
| Joint planner, speed reserve and state-check margins | `planning/slide31/phase10_ceiling.py` | `f41236168494af2ab49019b0f225df03d941f0659f58571b16278d1b390a4182` |
| Original execution and physical/semantic gates | `planning/slide31/native.py` | `32a3f80d86e9a195d25e1f11d5a0c7f78f6a90c169a66d79aad22844a03854b0` |
| Original execution and physical/semantic gates | `planning/slide31/checks.py` | `15787ea90285214283cbed140861419e29d696021743b049e80d68f1c1794281` |
| Language values and original graph placement margins | `planning/slide31/phase12_extract.py` | `20e06533169038ea0118e5baca3380b7fa560e7da3a2e448e37b49e8bbd77e74` |
| Language values and original graph placement margins | `planning/scene_graph/functions.py` | `24d562fb0cda7a5503b96460dfe55f2014c1342bc63c861f466a4e5a9a0d6eda` |
| Measured TCP, carrying-height and reach margins | `planning/slide31/phase8_tcp.py` | `19a95f091cbf6ae8d6566447144f5cc74aee319477aa40dae481b20a4f5e3479` |
| Measured TCP, carrying-height and reach margins | `planning/slide31/phase8_s6.py` | `b8563880c6a6af20331c862c31695e4c8f765ae30b0d90f9d346615355424f99` |
| Measured TCP, carrying-height and reach margins | `planning/slide31/phase8_reach.py` | `394aa99b9cb62b2446964722779467c2a45287234b1f9829f4c9e32e85d5b213` |
| Initialization and layout margins | `planning/slide31/phase9_grasp.py` | `6439bcfa58051a5231d1474ee93e3a5d88e62ebabf1488393e94de8c599e7fab` |
| Initialization and layout margins | `planning/slide31/phase12_layouts.py` | `b9fda1dd2d03c56f80f5db3c7cf840e8f787bde33ef9b1807d71646982a6d2eb` |
| Initialization and layout margins | `planning/slide31/phase13_layouts.py` | `9cdb2e9e03e896f03e20cd5807ef4c27b336e997f91bf46288ac6cb0d471c244` |
| GeoPFParams | `planning/geopf/planner.py` | `19eb608fa6b544c64d386792f44740e0f0ea329811650e2e533c23abd246571c` |
| ArmParams | `planning/geopf/wholebody.py` | `5ba690693eb2577692ef7d3134727f197dc51a398e0a5b17f4e9c022bfaced57` |
| TrackingBaseParams and TrackingParams | `planning/geopf/wholebody_tracking_s4.py` | `750e36a050b81b30c00d080ab5ab1d35f60af21601244f9a8d3e7a62ba300b3f` |
| TrackingBaseParams and TrackingParams | `planning/geopf/wholebody_tracking_s5.py` | `87b2b04cd686ef19d3a7e9cfb51397116a53f07459cd039aac39c552b4297071` |
| Original hand-margin, initial-path and GELATO baseline controls | `planning/geopf/hand_margin.py` | `8755e10f1c268fb5222113a1634e8b9074dd7c588744a64bee8fafca6eb8bccc` |
| Original hand-margin, initial-path and GELATO baseline controls | `planning/a2b/initial.py` | `52a19d23a8976d42756da53a9d43cd6b22e99bb9c06af9306cc7db01898df99d` |
| Original hand-margin, initial-path and GELATO baseline controls | `planning/gelato_runner.py` | `4d1c1658e57a2803776820fce53813a1748efdcfd808d0ab408f002a1cb98f51` |
| Original hand-margin, initial-path and GELATO baseline controls | `planning/slide31/phase8_m.py` | `7bf2423e675dd1e5a3d8052e5db57948d8b7ccf2d3fe9a4cde1c154874fed7cb` |

The pinned opensplat3d rule parameters come from `scene_graph_params.py` at submodule commit `301c71cfa69ab5cb1727e28c7139cd1356bd101c`; file SHA256: `ef5c1e1413400b7c5a0bc3911ed691dc595294fe5d604968e1b82b0aac1f39b4`.

The imported measured geometry and full-arm registration remain machine-readable:

- `scoop/resources/tcp.json`: `16103fd0ebb348dc131d0967b72160c24ba403429c82178f2c93f28259727b11`.
- `scoop/resources/tracking.json`: `f01536449c8c2fbca182ccc60c5a21143b4e4589254b1a5ebaada8e1852c8a2a`.

The legacy labels used by these source filenames are mapped to public method names in [results](results.md). The original GELATO source is unchanged and separately hashed in `third_party/gelato/SOURCE.json`.

For new scenes, retain the documented Panda base frame and table convention. The frozen semantic carrying-height calculation uses table surface z = `0.01156769 m`; other table conventions require a separately validated adaptation. The original physical and semantic thresholds are not retuned for the new release.


## Experimental hybrid configuration

`HYBRID_CONFIG` centralizes the new preference adapter settings separately from the preserved hard-gate configuration. The alpha order is 1, 0.75, 0.5, 0.25, 0; the GELATO proposal has forty waypoints; pose IK permits at most 160 evaluations per waypoint and retains the original 0.005 m position and 0.03 rad orientation tolerances. Dense joint checks retain the original maximum edge step of 0.02 rad and joint cap of 0.35 rad/s. The primary hybrid additionally checks hand/body segment speeds against the fixed task baseline speed times its original speed scale. Those initialized baseline measurements remain inputs, not newly estimated baseline averages.

Preference evaluation uses the actual new native SCOOP execution as its comparator. Its fixed settings are speed ratio 1.1, lateral displacement 0.01 m and 1001 normalized physical-time samples. These report settings never relax hard gates. Exact primary protocol and runtime fingerprints, separate POST-HOC policy provenance and all measured outcomes are in [results](results.md). The external conditional-cap diagnostic is not an installed configuration switch.
