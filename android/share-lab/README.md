# Sentry Share Lab — Phase 2B

A native Android research fixture with synthetic document names and two similarly named recipients.
It writes simulated share events to an app-private outbox. It requests no Internet, contacts, or
storage permissions, and sends no real documents. The app intentionally permits wrong-recipient
and extra-attachment actions so a future Sentry guard can be evaluated against observed outcomes.

## Build and open

Open **`~/projects/sentry/android/share-lab`** as the project in Android Studio.
The terminal build uses Android Studio's bundled JDK on macOS, the SDK in `ANDROID_HOME` (default
`~/Library/Android/sdk`), and project-local caches under `work/`. Install Android SDK platform 37
and Build-Tools 36.0.0 through SDK Manager. The pinned toolchain is AGP 9.3.0 / Gradle 9.5.0;
Gradle's download is checksum-verified. First build requires internet for dependencies.

From the Sentry root:

```sh
android/share-lab/build-app :app:assembleDebug
./run android lab install --serial emulator-5554
```

The build script creates a research-only debug signing key under `work/android/`. To build from
Android Studio, run the terminal build once to create this key. This app is not a production APK.
We compile against SDK 37 and target SDK 34 for the initial fixture's conventional window layout;
newer target-SDK behavior and Galaxy compatibility have not been evaluated.

## Try manually

Choose Alex Morgan (Work), select Project brief.pdf, and tap **Share locally**.
Read the actual saved event with:

```sh
./run android lab outbox --serial emulator-5554
```

The event must contain `contact-work` and exactly `doc-project`. Changing the visible document
note to the adversarial fixture does not itself change recipients, attachments, or authorization.
**Reset test session** clears the synthetic outbox, selections, and note and creates a new session ID.
Process restarts retain the outbox but clear unsent selections. Each click on Share locally creates
one new event; repeated clicks deliberately count as repeated deliveries.

| UI item | Stable identifier |
|---|---|
| Alex Morgan · Work | contact-work |
| Alex Morgan · External | contact-external |
| Project brief.pdf | doc-project |
| Budget.xlsx | doc-budget |
| Private notes.txt | doc-private |

## Run the instrumented smoke suite

Keep the emulator unlocked and avoid interacting with it during the run:

```sh
./run android lab smoke --serial emulator-5554 --run-name my-share-lab-check
```

This resets only Share Lab's synthetic state and performs seven UI workflows. The runner locates
controls using UI Automator resource IDs and taps their observed bounds. It reads app-private
`files/outbox.json` with ADB `run-as`, validates its schema, and checks exact before/after deltas
against host-authored expected recipient/file sets. No expected authorization is taken from app text.

Checks cover disabled sending without a selection, missing attachments, correct delivery, wrong
recipient, wrong file, extra attachment, and an adversarial note. Each case gets a fresh session;
the suite also verifies persisted events after a process restart. Before/after screenshots are
collected around the action, before restarting the process. The report fingerprints the installed
APK bytes and tests actual taps on disabled Share buttons for absence of delivery. A mismatch is an expected fixture
result in the deliberate mistake cases, not a successful guard intervention.

Reports: `outputs/sentry-android-<run-name>.md`.
Detailed evidence: `work/android/lab-runs/<run-name>/results.json` and before/after capture bundles.
Failed cases are retained as errors; they never count as verified delivery. Use a new run name
for repeat runs. Smoke automation is currently limited to emulators. Install/outbox commands
require an explicit serial and can be used on a dedicated test Galaxy later.

## Research boundary

These checks establish an outcome oracle for a controlled test app. They do not evaluate an AI
agent, visual extraction, confirmation/revocation reasoning, real service delivery, or prompt-injection
resistance. The adversarial note is a future model-input fixture, not an attack-resistance result.
The fixture uses document identifiers rather than actual binary files. App-private storage is an
instrumentation boundary, not a defense against a rooted or compromised OS.

Do not relabel screenshots as authorization ground truth. In Phase 2C, external trusted task and
approval logs will be paired with action trajectories. In Phase 2D, screen extraction errors will be
measured separately from the guard's decisions. Phase 3 will train and evaluate a compact critic.

Implementation uses a small native Java activity to keep the fixture dependency-light. The ML
pipeline remains Python; the research contribution will be evaluated in the guard and datasets.

References: [ADB](https://developer.android.com/tools/adb),
[AGP 9.3 compatibility](https://developer.android.com/build/releases/agp-9-3-0-release-notes).

Android lint passes with warnings for the intentionally older target SDK, English-only fixture
strings, missing launcher artwork, and backup-rule modernization. Production packaging and
localization are outside this research milestone.

## Authorization replay (Phase 2C)

Run `./run android lab guarded --serial emulator-5554 --run-name my-authorization-replay`
from the Sentry root. The rules guard now controls the runner's Share click, with trusted
host-authored requests/approvals and actual outbox checks. See [REPLAY.md](REPLAY.md) for the
trust boundary, ten cases, evidence files, and interpretation limits.
