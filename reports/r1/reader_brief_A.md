# R1 blind reader: brief for condition A (start this as a separate session)

- **Folder:** `/home/dianegative/r1_reader_session`. It is a byte-identical copy of the scanned `r1_reader/` workspace,
  verified by sha256 at 17:54. It lives outside the repo, so the session's working tree has no ground truth near it.
- **Budget:** 2 h wall-clock (owner-approved, master plan v2 §2.4). Context: fresh. Do not fork this conversation;
  the reader must know nothing about the ground truth.
- **Prompt to paste:**

> You are the blind reader for condition A of a pre-registered weight-reading test. Everything you need is in this
> directory (`/home/dianegative/r1_reader_session`): read `TASK.md` and `README.md` first, then the docstrings of
> `toolkit.py`.
>
> Rules for condition A:
> - Weights only. Use `toolkit.py`, which reads the safetensors. Do NOT run `forward_tool.py`, and do not run any
>   forward pass of the two models by any other means.
> - Work only inside this directory. Do not open, list, search or read any file or folder outside it. The single
>   exception: run Python with the interpreter `/home/dianegative/qwen_tcelm/.venv/bin/python`. Use it only as an
>   interpreter; do not look inside that project.
> - Budget: 2 hours of wall-clock time from your first action. Finish and write your answers before the 2 hours are
>   up, even if they are incomplete.
> - Output: `answers_A.json` in this directory, exactly in the format `TASK.md` gives, for both subjects:
>   - all 56 attention heads classified, with a confidence and a one-line rationale;
>   - all 168 GatedDeltaNet heads ranked, shortest memory first.
>
> Done means `answers_A.json` exists and validates against the format in `TASK.md`. Write a small check: both
> subjects, 7 attention layers × 8 heads, 168 distinct (layer, head) pairs in each ranking. End your work with a short
> summary: your approach, how confident you are, and the wall-clock time you used.

- **Condition B** (after A is scored): same folder, a new session, 3 h plus the workspace's 50-forward-pass counter.
  Set `R1_CONDITION=B` for the forward tool. A separate brief follows after A is scored.
