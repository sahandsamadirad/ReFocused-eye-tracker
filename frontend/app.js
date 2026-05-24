const STATE_URL = "/api/gaze/state";
const STREAM_URL = "/api/gaze/stream";
const POLL_MS = 400;

const verdictEl = document.getElementById("verdict");
const labelEl = verdictEl.querySelector(".label");
const metricsEl = document.getElementById("metrics");
const mYaw = document.getElementById("m-yaw");
const mGazeH = document.getElementById("m-gaze-h");
const mGazeV = document.getElementById("m-gaze-v");
const mEar = document.getElementById("m-ear");
const toggleBtn = document.getElementById("toggle-cam");
const camWrap = document.getElementById("cam-wrap");
const camImg = document.getElementById("cam");

const REASON_TEXT = {
  eyes_closed: "eyes closed",
  head_turned: "head turned",
  eyes_off_center: "eyes off-center",
  eyes_up: "looking up",
  eyes_down: "looking down",
};

function setClass(...classes) {
  verdictEl.classList.remove("looking", "not-looking", "no-face", "pending");
  for (const c of classes) verdictEl.classList.add(c);
}

function setVerdict(state) {
  if (state.reason === "camera_unavailable") {
    setClass("no-face");
    labelEl.textContent = "camera unavailable — grant permission";
    metricsEl.hidden = true;
    return;
  }
  if (!state.face) {
    setClass("no-face");
    labelEl.textContent = "no face detected";
    metricsEl.hidden = true;
    return;
  }
  if (state.looking) {
    setClass("looking");
    labelEl.textContent = "looking at screen";
  } else {
    setClass("not-looking");
    const reasons = (state.reason || "")
      .split("+")
      .map((r) => REASON_TEXT[r] || r)
      .filter(Boolean);
    labelEl.textContent =
      "not looking" + (reasons.length ? " · " + reasons.join(", ") : "");
  }
  metricsEl.hidden = false;
  mYaw.textContent = state.yaw?.toFixed?.(2) ?? "—";
  mGazeH.textContent = state.gaze_h?.toFixed?.(2) ?? "—";
  mGazeV.textContent = state.gaze_v?.toFixed?.(2) ?? "—";
  mEar.textContent = state.ear?.toFixed?.(2) ?? "—";
}

async function pollState() {
  try {
    const r = await fetch(STATE_URL, { cache: "no-store" });
    if (r.ok) setVerdict(await r.json());
  } catch (e) {
    /* keep polling */
  }
}

toggleBtn.addEventListener("click", () => {
  if (camWrap.hidden) {
    camImg.src = STREAM_URL + "?t=" + Date.now();
    camWrap.hidden = false;
    toggleBtn.textContent = "Hide camera ▴";
  } else {
    camImg.src = "";
    camWrap.hidden = true;
    toggleBtn.textContent = "Show camera ▾";
  }
});

setInterval(pollState, POLL_MS);
pollState();
