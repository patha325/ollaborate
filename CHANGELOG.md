# Changelog

## 0.2.0

- Optional supervised Run API with IDs, progress/state events, cancellation,
  timeouts, and shared model/tool call limits.
- Async tool approval callbacks; supervised tools are denied by default.
- Local SQLite run state and ordered event history, without automatic replay.
- Cancel and drain parallel teammates when another member fails.
- Existing Agent and Team calls remain compatible. Checkpoint/resume and
  application workspace features are not part of this release.


## 0.1.0 - 2026-09-22

- Initial alpha release.
- Agent tool loop and Pydantic structured outputs.
- Pipeline, panel, debate, and routing patterns.
- Lifecycle event hooks and inspectable contributions.


