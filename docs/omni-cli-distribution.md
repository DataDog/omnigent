# Distributing the `omni` CLI

This document compares packaging and distribution approaches for delivering the
Omnigent `omni` CLI (`omni = "omnigent.cli:main"` in `pyproject.toml`) to
engineers on macOS laptops and Linux workspaces, explains the wheel contents and
release-trigger model, and documents how users install and upgrade `omni` from
a private Python package index.

## Recommendation

**Distribute `omni` as lockstep pure-Python wheels on a private PEP 503 Python
package index (with separate testing/prerelease and stable indexes), installed
via `uv tool install`.**

A per-platform CLI archive manager remains a viable later option if
single-binary distribution is eventually required and the packaging pipeline
supports separate prerelease channels plus macOS notarization.

---

## Distribution Approach Comparison

| Dimension | Private PEP 503 wheel index + `uv tool install` (Recommended) | Per-platform CLI archive / package manager | Generic CI artifact store |
| --- | --- | --- | --- |
| **Python packaging** | Native pure-Python wheels (`py3-none-any`). One build serves all platforms; compiled transitive dependencies (`google-re2`, `pillow`, `psutil`, `zstandard`, `tiktoken`, `argon2-cffi`, `cryptography`, `keyring`) resolve natively per host from the fallback PyPI mirror. Optional extras (e.g. `omnigent[bedrock]`) work natively. | Per-platform `.tar.gz` archives. Requires building and verifying self-contained per-platform binaries or bundled runtimes (e.g. `pex --scie` or an embedded runtime + post-install hook when symlinks are stripped on extraction) plus macOS Developer ID code signing and notarization. | Generic build-time artifact storage rather than a user-facing CLI distributor. Typically discourages or blocks ecosystem package formats (`.whl`), requiring custom self-contained archives and a bespoke `curl \| sh` installer. |
| **Supported platforms & architectures** | `darwin-arm64`, `darwin-amd64`, `linux-amd64`, `linux-arm64` (plus Windows) from a single pure-Python wheel build. | `darwin-arm64`, `darwin-amd64`, `linux-amd64`, `linux-arm64`, built and tested separately per platform. | Arbitrary per-platform archives dispatched by a custom installer script. |
| **How updates reach users** | Standard `uv tool upgrade` (passing `--index` before `--default-index`); `omni upgrade` also works when `OMNIGENT_INDEX_URL` points directly at the channel index. | Package-manager upgrade command once a new catalog entry is published. | No package manager or built-in update flow; users must re-run a custom install script. |
| **Test / prerelease channel** | **Built-in:** publish prerelease wheels (PEP 440 `.devN` or release-candidate versions) to a separate testing index, isolated from the stable index. | Depends on the package manager; many internal CLI catalogs publish directly to a single production channel with no isolated prerelease channel. | Ad-hoc path prefixes only, often write-once with no native channel promotion or rollback. |
| **Operational overhead** | Low: reuses standard Python wheel tooling (`pyproject.toml`, `setup.py`, `scripts/build_subpackages.py`) and `uv`. | Higher: requires maintaining per-platform runtime bundles, post-install hydration, and macOS notarization in CI. | High: requires building and maintaining a custom installer, checksum verification, and upgrade flow. |

### Why pure-Python wheels fit `omni`

`omni` ships as three lockstep pure-Python (`py3-none-any`) wheels built from
this repository:

- `omnigent` (root `pyproject.toml`)
- `omnigent-client` (`sdks/python-client/pyproject.toml`)
- `omnigent-ui-sdk` (`sdks/ui/pyproject.toml`)

Because these three distributions contain no compiled extensions of their own, a
single CI wheel build serves macOS (`arm64`/`amd64`) and Linux
(`amd64`/`arm64`) equally well, while `uv` fetches platform-native wheels
for transitive dependencies from the fallback PyPI mirror.

---

## Recommended Publish Triggers & Verification Boundary

This repository includes a read-only GitHub Actions workflow
(`.github/workflows/omni-wheel-smoke.yml`) with no publish job and no secrets.
It verifies lockstep versions, builds all three wheels with the bundled web UI,
inspects wheel contents, and smoke-tests `uv tool install`, `omni --version`,
and `omni --help` on both macOS and Linux.

For downstream private-index publishing pipelines, separate publishing into two
triggers matching two isolated PEP 503 indexes:

1. **Testing / prerelease index — manual opt-in trigger (or non-release
   pipeline):**
   - Builds the three lockstep wheels from a chosen commit SHA, stamps a PEP 440
     prerelease version (for example `.devN` or `rcN`), and publishes to the
     testing index.
   - Avoids flooding the index on every commit while enabling end-to-end install
     verification before promotion.
2. **Stable index — human-approved release/tag promotion:**
   - Promoted only on a release branch or tag after explicit human approval, so
     unverified builds never reach the stable channel automatically.

---

## Wheel Contents & Build Expectations

`setup.py` (`_GenerateBuildInfo.run()`) adds four build-time artifacts when
building the `omnigent` wheel. Packaging pipelines should account for each:

| Build artifact | Included when `OMNIGENT_SKIP_WEB_UI=true`? | Works without it | Requires it | Packaging notes |
| --- | --- | --- | --- | --- |
| **Web UI SPA bundle** (`omnigent/server/static/web-ui/`, built by `pnpm --filter web run build`) | **No** (requires Node >= 22.13 + pnpm when enabled) | `omni --version`, `omni --help`, `omni doctor`, `omni config`, `omni login`, `omni setup`, `omni upgrade`, `omni uninstall`, remote-server / headless CLI and host commands (`omni host ...`, `omni <server-url> ...`, TUI chat). `omni server` still boots and serves API routes, returning an API-only explainer at `GET /`. | Local browser Web UI when running `omni server`, `omni start`, or bare `omni` locally. | To support the local browser Web UI out of the box, build the web UI (`pnpm install --frozen-lockfile --filter web && pnpm --filter web run build`) and omit `OMNIGENT_SKIP_WEB_UI=true` before `uv build --wheel`. |
| **Build metadata** (`omnigent/_build_info.py`: `BUILD_TIME_EPOCH`, `COMMIT_SHA`) | **Yes** (when built in a `.git` checkout with `git` on `PATH`) | Bare `omni --version` prints `omnigent <VERSION>` (or omits the SHA if `git` is absent). | `omni --version` printing the 8-character commit SHA and UTC build timestamp: `omnigent <VERSION> (<sha8>, built <UTC>)`. | Keep `.git` and `git` available at wheel build time so every published wheel is traceable to its exact source commit. |
| **Bundled example agents** (`omnigent/resources/examples/{polly,debby}`) | **Yes** (copied from `examples/`) | Commands passing an explicit agent or remote server. | Bare `omni` (first-run default -> `polly`), `omni polly`, and `omni debby`. | Build from a full checkout; do not strip `examples/`. |
| **Maintenance scripts** (`omnigent/resources/scripts/uninstall_oss.sh`) | **Yes** (copied from `scripts/`) | All normal CLI commands. | `omni uninstall` script fallback. | Automatically copied from a full checkout. |
| **Lockstep sibling wheels** (`omnigent`, `omnigent-client`, `omnigent-ui-sdk`) | **Yes** — all three must share the exact same PEP 440 version | Core CLI, host, server, Claude Code, and OpenAI Agents harnesses live in core `[project].dependencies`. Optional extras resolve from the fallback PyPI mirror. | `omnigent[slack]` pins `omnigent-slack==<VERSION>`; include the `omnigent-slack` wheel on the index if users install that extra. | Stamp all lockstep versions together via `scripts/update_versions.py`. |

### Version Stamping Note for `omni --version`

`omni --version` reads the runtime constant `VERSION` from
`omnigent/version.py` (not `importlib.metadata`) and appends `COMMIT_SHA`
and `BUILD_TIME_EPOCH` from `omnigent/_build_info.py`. If a repackaging or
prerelease build stamps a custom PEP 440 version into `pyproject.toml` (for
example `.devN` or `+local`), it **must also sync `omnigent/version.py`**
via `python scripts/sync_version_py.py` (or bump all lockstep files together
with `scripts/update_versions.py`) before running `uv build --wheel` so that
`omni --version` displays the full stamped version string.

---

## Installing and Upgrading `omni` from a Private Index

Replace the example URLs below with your private PEP 503 release/testing index
and fallback PyPI mirror.

> **Important (`uv` index precedence):** Always pass the release/testing
> channel first with `--index` and the fallback dependency mirror last with
> `--default-index`. Avoid pairing `--index-url` with `--extra-index-url`,
> because `uv` searches `--extra-index-url` **before** `--index-url`,
> which can cause the fallback mirror to shadow packages from your private
> channel.

### Testing / prerelease channel

```bash
uv tool install --python 3.12 --prerelease=allow \
  --index https://packages.example.com/testing/simple/ \
  --default-index https://pypi.example.com/simple/ \
  omnigent
```

### Stable channel

```bash
uv tool install --python 3.12 \
  --index https://packages.example.com/simple/ \
  --default-index https://pypi.example.com/simple/ \
  omnigent
```

### Verify the installed build

```bash
omni --version
omni --help
```

`omni --version` prints the version from `omnigent/version.py` along with the
8-character commit SHA and UTC build timestamp from `omnigent/_build_info.py`
(for example, `omnigent 0.22.0 (d3fee1f2, built 2026-04-15T18:00:00Z)`).

### Upgrading

Pass the same `--index` / `--default-index` order to `uv tool upgrade`:

```bash
# Testing / prerelease channel:
uv tool upgrade --prerelease=allow \
  --index https://packages.example.com/testing/simple/ \
  --default-index https://pypi.example.com/simple/ \
  omnigent

# Stable channel:
uv tool upgrade \
  --index https://packages.example.com/simple/ \
  --default-index https://pypi.example.com/simple/ \
  omnigent
```
