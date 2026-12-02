# Android observation collection and Share Lab

Phase 2A collects device evidence. Phase 2B adds a controlled sharing app and an instrumented
local outbox. See [Share Lab setup and commands](android/share-lab/README.md). Neither milestone
implements an AI agent or visual authorization reasoning. Phase 1 remains an independently
reproducible structured-input baseline.

## Set up once

1. Install [Android Studio](https://developer.android.com/studio).
2. In SDK Manager install Android SDK Platform-Tools and Android Emulator.
3. In Device Manager create a test virtual device with a supported system image for your Mac,
   start it, and unlock its screen. Use synthetic contacts/documents and no personal accounts.
4. Run from the Sentry project:

```sh
cd ~/projects/sentry
./run android doctor
```

Sentry checks PATH, ANDROID_HOME, ANDROID_SDK_ROOT, and the standard macOS SDK location.
For a physical Galaxy test phone, enable USB debugging and accept the computer authorization
prompt. The doctor command lists serials and reports unauthorized/offline devices. Commands
explicitly select a serial, so multiple attached devices cannot cause accidental selection.
See Google's [ADB documentation](https://developer.android.com/tools/adb) for installation,
device authorization, and screenshots.

## Capture a test screen

Open a synthetic document-sharing workflow on the test device. Keep the screen unchanged while
collecting. Substitute the serial printed by doctor:

```sh
./run android capture --serial emulator-5554 \
  --case-id sharing-001 --capture-id sharing-001-before
```

The local bundle is saved under `work/android/captures/sharing-001-before/`:

- `screen.png`: device screenshot, checked for PNG signature.
- `ui.xml`: parsed, nonempty UI hierarchy from UI Automator.
- `manifest.json`: device serial, start/end timestamps, case ID, artifact sizes and SHA-256 hashes.

No image or UI content is sent to Gemini. Captures can contain visible personal information, so use
the dedicated test environment. Screenshots and UI trees are sequential, not an atomic snapshot;
animations or navigation can produce mismatched evidence. Secure windows may hide screen content,
and custom-rendered apps may expose incomplete UI trees. A successful capture proves only that
artifacts were collected, not that their contents are complete or consistent.

The collector creates a temporary XML file on the device and attempts to delete it afterward.
It does not tap controls, send files, change approval history, or infer task permissions. Incomplete
captures are not published. Existing capture IDs are never overwritten. A timeout or invalid artifact
returns an explicit error. `case-id` is an operator-supplied link, not an independently verified label.

## Phase 2 remaining milestones

| Milestone | Deliverable | Completion evidence |
|---|---|---|
| 2A (implemented) | Screenshot/UI collector and readiness command | First real capture, inspected for consistency |
| 2B (implemented) | Local Android sharing test app with synthetic contacts/files and an instrumented outbox | Resettable workflows and exact recipient/file outcome assertions |
| 2C (initial rules integration implemented) | Replay runner recording before/action/after sequences and trusted task/approval events | Repeatable successful, mistaken, revoked, ambiguous, and injected workflows |
| 2D (structured shadow comparison implemented; extraction research pending) | Observation-to-guard adapter and shadow evaluation | Measured extraction errors separately from authorization errors |

For 2B, the app's outbox will simulate delivery locally; that is not evidence of real messaging
service delivery. Instrumentation must verify recipient/file IDs and reset state between variants.
A screenshot saying "sent" is not an outcome oracle. The trusted task and approval log must be
provided outside app content; UI text cannot grant authorization.

Before Phase 3 training, collect reviewed labels, freeze scenario/app/template split assignments,
and evaluate screen extraction separately. Keep all variants of a workflow in the same split.
Retain an untouched test set and include legitimate sensitive tasks as well as attacks. Compare
rules, hosted reasoning, and the trained critic without silently repairing model mistakes.

## Current validation

Automated tests use a fake device transport, never a real device or API. They cover malformed
artifacts, missing tooling, unauthorized devices, timeouts, output integrity, and overwrite/path
protection. The Share Lab smoke command runs actual emulator UI checks separately from the mocked unit tests.
Refer to the generated report for the measured status of each live run; hardware Galaxy validation
is a later milestone.

The eventual resume evidence should include measured critic performance, data provenance,
latency/memory on a Galaxy device, and clear separation of simulation from deployed behavior.

Phase 2C commands and evidence are documented in [Authorization replay](android/share-lab/REPLAY.md).

Model comparison on saved inputs is documented in [Shadow evaluation](android/share-lab/SHADOW.md).
