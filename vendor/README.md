# vendor

Vendored copies of the native dependencies, in their upstream directory layout.
There are no git submodules: `git clone` gives you everything the builds need,
and every build (CocoaPods, the CMake projects, the tests) compiles these
files in place.

| Directory | Upstream | What is vendored |
| --- | --- | --- |
| `llama.cpp/` | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `include/`, `src/`, `common/`, `ggml/{include,src}` (CPU, Metal, BLAS, OpenCL, Hexagon, CUDA, Vulkan, WebGPU backends), the library part of `tools/mtmd/`, `vendor/{nlohmann,hash,miniaudio,wuffs,sheredom,cpp-httplib}`, and the CMake project files |
| `codec.cpp/` | [mybigday/codec.cpp](https://github.com/mybigday/codec.cpp) | `include/`, `src/`, `common/`, `examples/utils/` |
| `OpenCL-Headers/` | [KhronosGroup/OpenCL-Headers](https://github.com/KhronosGroup/OpenCL-Headers) | `CL/` |
| `OpenCL-ICD-Loader/` | [KhronosGroup/OpenCL-ICD-Loader](https://github.com/KhronosGroup/OpenCL-ICD-Loader) | the CMake project that builds the Android `libOpenCL.so` link stub |

`VERSIONS` pins the upstream ref and resolved commit of each tree. The exact
file list lives in `scripts/sync-vendor.sh`.

`llama.cpp/` serves two consumers. llama.rn's builds pick their sources from
`cmake/rnllama-sources.cmake` and `llama-rn.podspec`. [llama.node](https://github.com/mybigday/llama.node)
syncs llama.rn and builds the same tree through upstream's own CMake project
(`add_subdirectory(vendor/llama.cpp)`), which is why the tree also carries the
`CMakeLists.txt`/`cmake/` files, all of `common/`, `vendor/cpp-httplib`,
`vendor/sheredom`, the CUDA/Vulkan/WebGPU backends and the wasm CPU kernels.
llama.rn never compiles those; its source lists filter them out, and the npm
package leaves out the three desktop backends. Note that upstream's
`cmake/build-info.cmake` reads the enclosing git checkout, so a build through
that project reports llama.rn's commit, not llama.cpp's; the pinned upstream
commit is in `VERSIONS` and `src/version.ts`.

## Updating a dependency

1. Edit the `*_REF` line in `VERSIONS` (a tag such as `b10829`, a branch, or a commit).
2. Run `npm run sync:vendor`. It fetches the upstream repo into
   `~/.cache/llama.rn/` (override with `LLAMA_RN_CACHE_DIR`), exports the
   subset, applies `scripts/patches/<dep>/*.patch`, regenerates
   `src/version.ts` and the version headers upstream normally produces at
   build time (`src/llama-version.h`, `ggml/src/ggml-version.h`,
   `common/build-info.cpp`), and writes the resolved `*_COMMIT` back.
3. Review the patches the sync rebased and fix the ones it could not (see
   [When a patch stops applying](#when-a-patch-stops-applying)), then commit
   the result.

The daily `sync-llama-cpp` workflow does exactly this for the newest llama.cpp
`bNNNNN` release via `scripts/update-llama-cpp.sh`, on the `auto/sync-llama.cpp`
branch. The branch and its PR are pushed even when the sync or a build fails
(the PR description says which step broke), and while that PR is open later
runs commit on top of the branch instead of resetting it, so fixes pushed there
by hand survive.

## Patching upstream code

Patches are plain `-p1` unified diffs against the upstream tree, one file per
patch, under `scripts/patches/<dep>/`. Text above the first `---` line is kept
when a patch is regenerated, so use it to explain why the patch exists.

To change or add one:

1. Edit the file in place, e.g. `vendor/llama.cpp/src/llama-arch.cpp`.
2. Regenerate the patch from the pristine upstream file:

   ```bash
   scripts/update-patch.sh llama.cpp src/llama-arch.cpp barbet-llama-arch.cpp
   ```

   A file upstream does not have becomes a file-creating patch
   (`src/models/barbet.cpp` is one).
3. `npm run sync:vendor` must leave the tree unchanged (`git status` clean);
   that is the check that the patch set is complete.

Do not edit vendored files without regenerating the patch: the next sync
re-exports upstream and reapplies only what is in `scripts/patches/`.

### When a patch stops applying

A patch stops applying when upstream changes the lines it touches or the ones
around them. `sync-vendor.sh` then redoes it as a 3-way merge between the
patched file of the previous pin and the new upstream file, and rewrites the
patch from the result:

| Upstream | Result |
| --- | --- |
| changed lines near the patch | merged, the patch is regenerated |
| added lines at the same spot as the patch (one more entry at the end of the same list) | both additions are kept, upstream's first |
| took the change | the patch shrinks, or is removed when nothing is left |
| changed the same lines differently | the sync fails; the vendored file is left with conflict markers |

For a conflict, resolve the markers in the vendored file, run the
`scripts/update-patch.sh` command the sync printed, and sync again. The other
patches are still applied and every failure is reported in one run.

A rebased patch shows up in `git status` (the sync PR lists them). Read its
diff: a merge that applies is not always right, e.g. keeping both additions
cannot tell that two enum entries now share a value. This is also why an entry
added to a list upstream keeps appending to (a `case` group, an enum) goes at
the head of that list with a value of its own, not at the tail.

What a merge cannot fix still fails in the builds: an upstream API a patch or
`cpp/` calls that changed, or a new placeholder in the version templates (the
sync stops on an unfilled one).

## Generated files inside the trees

These are produced by scripts, not synced from upstream. `sync-vendor.sh`
never deletes them:

- `llama.cpp/src/llama-version.h`, `llama.cpp/ggml/src/ggml-version.h`,
  `llama.cpp/common/build-info.cpp` (committed, written by the sync)
- `llama.cpp/ggml/src/ggml-metal/ggml-metal-embed-*.s` (gitignored, written by
  `npm run bootstrap`; the Metal kernels embedded into the Apple frameworks)
- `llama.cpp/ggml/src/ggml-hexagon/htp/v73/` (gitignored, written by
  `scripts/build-hexagon-htp.sh`; FastRPC stub for the Android HTP build)
