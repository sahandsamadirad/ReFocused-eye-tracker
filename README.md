# refocused-vision — Camera Gaze Module

> **Status: merged.** This directory is the original standalone prototype of
> the **vision (gaze)** signal. It has been folded into the unified
> ReFocused build at `../ReFocused/services/vision/` as a verbatim copy
> (same MediaPipe model, same landmark indices, same thresholds, same
> `analyze()` / `GazeService` code paths). See
> `../ReFocused/structure.md` for the merged layout and
> `../ReFocused/planning.md §2` for the move procedure.
>
> The merged build runs this code on port **8001** (was 5050) and the
> orchestrator at port 8000 talks to it via `${VISION_URL}`. Algorithms
> here are the source of truth; any future tweak should happen in this
> repo first, then be copied into `services/vision/`.

A privacy-first desktop assistant for **neurodivergent programmers** (ADHD focus) that detects when you drift from a coding task and helps you come back by summarizing what you were doing, what's left, and giving you the **smallest possible next step** to restart.

The core insight: the hard problem isn't *getting distracted*. It's the **cost of coming back** — re-loading the mental state needed to continue. ReFocused does that re-loading work for you.

---

## The Problem

Existing focus tools (timers, blockers, to-do lists) assume the user already knows:

- what the task is
- how to break it down
- what the next step is
- when they got distracted
- how to restart after leaving

For people with ADHD or executive dysfunction, **that planning and re-entry work is the hard part**. ReFocused does it automatically by reading your real work artifacts (active file, window title, git context) and turning them into a one-glance recovery card.

---

## How It Works — 5 Models, 2 Routes

### The 5 Models

| # | Model | What it does |
|---|---|---|
| 1 | **Task Breakdown** | Takes the user's goal (typed, or inferred from active file + window + git context) and splits it into small concrete subtasks. |
| 2 | **Time Allocation** | Estimates how long each subtask takes. Day-one baseline from clinical ADHD research (≈20 min focus window, task-type estimates). Later: per-user RL. |
| 3 | **Distraction Detection** | Watches activity. Idle, window/app switching, **camera gaze**, eventually voice + cross-device. Categorizes deterministically *first* (idle / drift / stuck / distracted), then hands off to AI. |
| 4 | **Summary Generator** | Triggered when distraction is detected. Looks back at recent context and produces a recovery card grounded in ADHD re-entry research: warm tone, no shame, one concrete next action. |
| 5 | **Sprint Model** | Generates context-aware sprints (not a generic Pomodoro). Each sprint has a real goal, 2–3 micro-steps, and a time estimate. |

### The 2 Routes

```
Route 1 — Prevention                       Route 2 — Recovery
(predict drift before it happens)          (drift already happened, get me back)

behavior pattern + time allocation         distraction detected
        ↓                                          ↓
"You've been at this 18 min,               summary generator reads recent context
 you usually drift at 20"                          ↓
        ↓                                  recovery card:
suggest 5-min structured break             - what you were doing
        ↓                                  - what you finished
user returns with context intact           - what's left
                                           - next tiny step
                                                   ↓
                                           "Start a 10-minute sprint?"
```

---

## Scope: This Repo

**Hackathon build = Recovery route only, programmers only, clinical baselines (no live RL).**

### What ships for the demo
- Active window polling
- VSCode active-file watcher
- Idle detector (keyboard/mouse)
- Camera gaze detector (**already prototyped — `gaze_detection.py`**)
- Rule-based distraction classifier (idle / drift / stuck / distracted)
- Claude API for summary + task breakdown
- Hardcoded ADHD time baselines
- Recovery card UI + sprint timer (HTML/JS, served by Flask)

### What we cut (but pitch as the vision)
- Voice detection
- IoT mesh across devices (phone, laptop, tablet)
- Live RL personalization
- Prevention route

### The demo moment
A judge watches you "work" in VSCode, switch to YouTube, come back — and the app says:

> *"You were building the login handler. You got the form rendering. The submit function is still empty. Your next step: open `LoginForm.tsx` and add a `console.log` to the button. Ready for an 8-minute sprint?"*

That sentence, generated automatically from real context, is the win condition.

---

## Architecture

```
┌─────────────────────────── Desktop App ───────────────────────────┐
│                                                                    │
│  ┌──────────────────┐    ┌─────────────────────────┐               │
│  │ Context Capture  │    │ Distraction Detection   │               │
│  │  · active window │───▶│  · idle (kbd/mouse)     │               │
│  │  · VSCode file   │    │  · app/tab switching    │──┐            │
│  │  · git context   │    │  · camera gaze ◀── you  │  │            │
│  └──────────────────┘    └─────────────────────────┘  │            │
│           │                                            ▼            │
│           │                              ┌──────────────────────┐   │
│           └─────────────────────────────▶│ Deterministic        │   │
│                                          │ Classifier           │   │
│                                          │ idle/drift/stuck/dis │   │
│                                          └──────────┬───────────┘   │
│                                                     │               │
│                          ┌──────────────────────────▼────────────┐  │
│                          │ AI Layer (Claude)                     │  │
│                          │  · infer current objective            │  │
│                          │  · summarize progress                 │  │
│                          │  · generate micro-steps               │  │
│                          └──────────┬────────────────────────────┘  │
│                                     │                               │
│  ┌─────────────────────┐  ┌─────────▼────────────┐                  │
│  │ Time Allocation     │─▶│ Sprint Builder       │                  │
│  │ (ADHD baselines)    │  │  2–3 micro-steps     │                  │
│  └─────────────────────┘  │  + per-step ETA      │                  │
│                           └──────────┬───────────┘                  │
│                                      │                              │
│                           ┌──────────▼───────────┐                  │
│                           │ Recovery UI (Flask)  │                  │
│                           │  card + sprint timer │                  │
│                           └──────────────────────┘                  │
└────────────────────────────────────────────────────────────────────┘
```

---

## Proposed File Structure

```
refocused/
│
├── README.md
├── LICENSE
├── requirements.txt
├── face_landmarker.task               # MediaPipe model (committed, ~3.8 MB)
│
├── server.py                          # Flask: frontend ↔ backend bridge
│
├── backend/
│   ├── __init__.py
│   ├── main.py                        # event loop, wires modules together
│   │
│   ├── context/                       # ── Layer 1: what is the user doing?
│   │   ├── __init__.py
│   │   ├── window_poll.py             # active window title (30s tick)
│   │   ├── vscode_watcher.py          # active VSCode file
│   │   └── git_context.py             # current branch + last commit
│   │
│   ├── distraction/                   # ── Layer 2: are they drifting?
│   │   ├── __init__.py
│   │   ├── classifier.py              # rule-based: idle/drift/stuck/distracted
│   │   ├── idle.py                    # keyboard/mouse listener
│   │   ├── app_switch.py              # app + tab switching signal
│   │   └── gaze/                      # camera gaze (current code lives here)
│   │       ├── __init__.py
│   │       └── detector.py            # ← gaze_detection.py moves here
│   │
│   ├── ai/                            # ── Layers 3 & 4: understand + summarize
│   │   ├── __init__.py
│   │   ├── claude_client.py           # Anthropic SDK wrapper, prompt caching
│   │   ├── task_breakdown.py          # goal → subtasks
│   │   └── summary.py                 # recent context → recovery card
│   │
│   ├── timing/                        # ── Time Allocation Model
│   │   ├── __init__.py
│   │   ├── baselines.py               # hardcoded ADHD clinical stats
│   │   └── allocator.py               # subtask → ETA
│   │
│   └── sprint/                        # ── Sprint Model
│       ├── __init__.py
│       └── builder.py                 # subtasks + ETAs → sprint object
│
├── frontend/
│   ├── index.html                     # recovery card + sprint UI
│   ├── style.css
│   └── app.js                         # polls /state, renders
│
├── notebooks/
│   └── gaze_detection.ipynb           # research/demo notebook (current)
│
├── research/
│   └── adhd_baselines.md              # citations for the time estimates
│
└── docs/
    ├── architecture.md                # this README, deeper
    └── hackathon_scope.md             # in / out / cut for Monday
```

### Why these folders?

- **`context/`** is *read-only observers* — they only report "what's happening." No decisions here.
- **`distraction/`** is the *deterministic layer* — rules, not AI. The idea doc is emphatic: rule-based categorization comes **before** the AI sees anything.
- **`ai/`** is the *only* place that talks to Claude. Centralizing the prompt + caching boundary makes both cheaper and easier to test.
- **`timing/`** is split from `sprint/` because the **baselines are research-grounded** and worth their own module + citation file (`research/adhd_baselines.md`).
- The current `gaze_detection.py` becomes `backend/distraction/gaze/detector.py` — it's one signal feeding the classifier, not a top-level concern.

---

## Two-Person Split (from the idea doc)

| Dev 1 — The Engine | Dev 2 — The Experience |
|---|---|
| `context/` (window + VSCode + git) | `frontend/` (recovery card UI) |
| `distraction/` (idle + classifier + gaze) | Sprint timer UI |
| `ai/claude_client.py` + prompts | Pitch deck (5 slides) |
| `timing/baselines.py` | Demo script + polish |

---

## Weekend Priority Order

1. Window title polling prints to console.
2. Claude summary prompt tested against fake context data.
3. Static recovery card UI renders.
4. Flask wires the two halves.
5. End-to-end loop: VSCode → distraction trigger → recovery card → sprint.

---

## Current Status

| Module | State |
|---|---|
| `gaze_detection.py` (camera gaze) | **Prototyped**, runs against webcam, outputs `LOOKING / NOT LOOKING` |
| `face_landmarker.task` | Downloaded, committed |
| Everything else | **Not started** — scaffold next |

---

## Naming / Branding

Final name: **ReFocused** (from the idea doc). Internal one-liner:

> *A context-aware executive-function layer for digital work.*
