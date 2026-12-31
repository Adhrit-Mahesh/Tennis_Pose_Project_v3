// The front end. It sends the video to the back end (app/api.py) and shows what comes back.
// There's no tennis math here. That all happens in src/.

const $ = (id) => document.getElementById(id);

// Make an element: make("p", "soft", "Hello") -> <p class="soft">Hello</p>
// Text is always added as plain text, so nothing in it can run as code.
function make(tag, className, ...children) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.append(...children);
  return el;
}


// ---------- Picking a video ----------

function showFileName() {
  const file = $("video").files[0];
  $("box-title").textContent = file ? file.name : "Choose a video";
  $("box-help").textContent = file ? "Ready to go. Click here to pick a different one." : "Or drop one here. Film from the front with your whole body in the frame, start a couple of seconds before you swing, and hit 5 or more.";
  $("error").hidden = true;
}

$("video").addEventListener("change", showFileName);

for (const type of ["dragover", "dragleave", "drop"]) {
  $("box").addEventListener(type, (event) => {
    event.preventDefault();
    $("box").classList.toggle("over", type === "dragover");
    if (type === "drop" && event.dataTransfer.files.length) {
      $("video").files = event.dataTransfer.files;
      showFileName();
    }
  });
}

// remember the name and hand on this device, so you don't type them every time
try {
  $("player").value = localStorage.getItem("player") || "";
  if (localStorage.getItem("hand") === "left") document.querySelector("[value=left]").checked = true;
} catch { /* the browser blocks saving. no big deal */ }


// A random ID for this browser, so your history can't mix with someone who has the same name.
// It isn't tied to anything about you. No ID means the coach just won't remember you.
function deviceId() {
  try {
    let id = localStorage.getItem("device");
    if (!id) {
      id = [...crypto.getRandomValues(new Uint8Array(16))].map((n) => n.toString(16).padStart(2, "0")).join("");
      localStorage.setItem("device", id);
    }
    return id;
  } catch { return null; }
}


// ---------- Sending it to the coach ----------

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const hand = document.querySelector("[name=hand]:checked").value;
  const player = $("player").value.trim();
  try {
    localStorage.setItem("player", player);
    localStorage.setItem("hand", hand);
  } catch { /* same as above */ }

  const body = new FormData();
  body.append("file", $("video").files[0]);
  body.append("hand", hand);
  const device = deviceId();
  if (player && device) {
    body.append("player", player);
    body.append("device", device);
  }

  const stopWaiting = startWaiting();
  try {
    const response = await fetch("/analyze", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "That video didn't work. Try a different one.");
    showResults(data);
  } catch (error) {
    // fetch throws a TypeError when it can't reach the server at all
    $("error").textContent = error instanceof TypeError
      ? "Can't reach the coach. Check that uvicorn is still running, then try again."
      : error.message;
    $("error").hidden = false;
  } finally {
    stopWaiting();
  }
});

// Show the waiting screen and run the clock. Returns a function that undoes it.
function startWaiting() {
  const start = Date.now();
  const tick = () => {
    const s = Math.floor((Date.now() - start) / 1000);
    $("clock").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  };
  tick();
  const timer = setInterval(tick, 1000);
  $("form").hidden = true;
  $("error").hidden = true;
  $("results").hidden = true;
  $("working").hidden = false;
  return () => {
    clearInterval(timer);
    $("form").hidden = false;
    $("working").hidden = true;
  };
}


// ---------- Showing the coaching ----------

function showResults(data) {
  const page = $("results");
  page.replaceChildren();

  for (const [shot, coaching] of Object.entries(data.coaching)) {
    page.append(shotSection(shot, coaching));
  }
  if (!data.swings.length) {
    page.append(
      make("h2", "", "I didn't find a swing"),
      make("p", "", "Make sure your whole body is in the frame, and that the video starts a couple of seconds before you swing."),
    );
  } else {
    if (data.problem) {
      page.append(make("h2", "", "Try filming from the front"), make("p", "", data.problem));
    } else if (!Object.keys(data.coaching).length) {
      page.append(
        make("h2", "", "I couldn't tell which shots these were"),
        make("p", "", "I don't want to guess and give you the wrong advice. Try filming from the front, with your whole body in the frame and a short pause between swings."),
      );
    }
    page.append(swingList(data.swings));
  }

  const again = make("button", "again", "Analyze another video");
  again.addEventListener("click", () => {
    $("form").reset();
    try { $("player").value = localStorage.getItem("player") || ""; } catch { /* fine */ }
    showFileName();
    window.scrollTo({ top: 0 });
    $("video").focus();
  });
  page.append(again);

  page.hidden = false;
  page.scrollIntoView();
  page.focus({ preventScroll: true });
}

// One shot type (like "Forehand") and everything the coach said about it
function shotSection(shot, coaching) {
  const n = coaching.facts.swings;
  const title = make("h2", "", shot[0].toUpperCase() + shot.slice(1), make("small", "", `${n} swing${n === 1 ? "" : "s"}`));
  return make("section", "shot", title, ...coaching.parts.map(showPart));
}

// Each kind of thing the coach says gets its own look. The kinds come from coach() in src/coach.py
function showPart(part) {
  switch (part.kind) {
    case "overall":
      return overall(part);
    case "fix":
      return make("p", "fix", part.text);
    case "compare":
      return make("div", "bar", drawBar(part.bar), make("p", "soft", part.text));
    case "cue":
      return make("p", "cue", part.text);
    case "drill":
      return make("div", "drill", make("h3", "", `Try this: ${part.title}`), make("p", "", part.text));
    case "odd":
      return make("div", "odd", make("h3", "", "Swings that slipped"), make("p", "", part.text));
    case "feet":
      return make("div", "odd", make("h3", "", "Your feet"), make("p", "", part.text));
    case "later":
    case "note":
      return make("p", "soft", part.text);
    default:   // progress, praise, clear
      return make("p", "", part.text);
  }
}

// The whole video in a few lines
function overall({ work, good }) {
  const list = make("ol", "", ...work.map((item) => make("li", "", make("strong", "", item.cue), make("span", "soft", item.why))));
  const box = make("div", "overall", make("h3", "", "What to work on"), list);
  if (good.length) {
    const names = good.length > 1 ? `${good.slice(0, -1).join(", ")} and ${good[good.length - 1]}` : good[0];
    box.append(make("h3", "", "What's already good"), make("p", "", names[0].toUpperCase() + names.slice(1) + "."));
  }
  box.append(make("h3", "start", "Start here"));
  return box;
}

// Draw the pros' range as a line and you as the ball
function drawBar({ you, low, high, unit }) {
  const min = Math.min(you, low);
  const room = (Math.max(you, high) - min) * 0.15;
  const width = Math.max(you, high) - min + 2 * room;
  const at = (value) => ((value - min + room) / width) * 100;

  const pros = make("div", "pros");
  pros.style.left = `${at(low)}%`;
  pros.style.width = `${at(high) - at(low)}%`;
  const ball = make("div", "you");
  ball.style.left = `${at(you)}%`;

  const youTag = make("span", "tag tag-you", `You ${you}${unit}`);
  const prosTag = make("span", "tag tag-pros", `Pros ${low} to ${high}${unit}`);
  placeTag(youTag, at(you));
  placeTag(prosTag, (at(low) + at(high)) / 2);

  const track = make("div", "track", pros, ball, youTag, prosTag);
  track.setAttribute("aria-hidden", "true");   // the sentence under it says the same thing
  return track;
}

// Center a label on its spot, but keep it from hanging off either end
function placeTag(tag, percent) {
  tag.style.left = `${percent}%`;
  tag.style.transform = `translateX(-${percent}%)`;
}

function swingList(swings) {
  const table = make("table", "", make("tr", "", make("th", "", "Swing"), make("th", "", "Shot"), make("th", "", "How sure")));
  swings.forEach((swing, i) => {
    const sure = Math.round(swing.confidence * 100);
    // the back end decides which swings to coach (mark_counted in src/analyze.py)
    const name = swing.measured.one_handed ? "one-handed backhand" : swing.shot;
    const shot = swing.counted ? name : `Maybe a ${swing.shot}, so I skipped it`;
    table.append(make("tr", "", make("td", "", String(i + 1)), make("td", swing.counted ? "shot-name" : "", shot), make("td", "", `${sure}%`)));
  });
  return make("section", "swings", make("h2", "", "Every swing I found"), table,
    make("p", "soft limits", "I only see your body. I can't judge your toss, your grip or where the ball went. For your feet, I can only tell when one swing was very different from your others."));
}
