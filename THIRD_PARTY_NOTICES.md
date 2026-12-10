# Third-party provenance and licenses

MARS derives from GenSafe-Nav. The root MIT license (Jianpeng Yao, 2025), upstream authorship, and the acknowledgements in `README.md` are preserved. Local release modifications do not remove upstream rights or notices.

- `gst_updated/LICENSE` retains the GST subtree's existing license.
- `Python-RVO2/LICENSE` retains the RVO2 subtree's Apache-2.0 license; copyright headers and upstream attribution are preserved. MARS modifies `Python-RVO2/setup.py` so CMake configuration can be retried after a failed build.
- The upstream documentation acknowledges CrowdNav, CrowdNav++, Gumbel Social Transformer, DtACI and OmniSafe. Preserve those acknowledgements when documenting derived components.
- `LICENSES/OpenAI-Baselines-MIT.txt` supplies the OpenAI Baselines MIT text; existing subtree headers are preserved.
- `LICENSES/CrowdNav-MIT.txt` and `LICENSES/CrowdNavPlusPlus-MIT.txt` preserve the foundational projects' license texts. Their inherited interfaces and environments remain attributable to their authors.
- `rl/ppo/lagrange.py` retains its OmniSafe Apache-2.0 header. `LICENSES/OmniSafe-Apache-2.0.txt` supplies the full official license. MARS modifies this module with a nonnegative projection and diagnostics; these changes do not replace its Apache terms.
- `dt_aci/one_step_dtai.py` is the Python implementation distributed by GenSafe-Nav and based on DtACI. MARS does not redistribute it or grant rights to it.

The standalone distribution excludes `dt_aci/one_step_dtai.py` and the GST predictor checkpoint and its serialized arguments. Matching GST artifacts also occur in CrowdNav++. A matching hash identifies the file, not its license. Users who are entitled to use these upstream resources can install them locally following the README; do not include the resulting ignored files in archives or releases. Do not infer a model-weight license from `gst_updated/LICENSE`.

ORCA and social-force pedestrian policies are the unmodified GenSafe-Nav implementations. The root MIT license covers MARS-owned code and the bundled MARS navigation checkpoint `trained_models/Ours/checkpoints/00000.pt`, without replacing the terms applicable to modified third-party components. The checkpoint is not a GenSafe-Nav or GST weight. No raw datasets or HEIGHT implementation are distributed.

The `ORCA`, `SF` and `GensafeNav` robot profiles use GenSafe-Nav's saved Python configurations. The optional official GenSafe-Nav navigation checkpoint (`Ours_GST/checkpoints/05207.pt` upstream) is not redistributed; the preparation tool can verify and install it from an authorized local checkout.
