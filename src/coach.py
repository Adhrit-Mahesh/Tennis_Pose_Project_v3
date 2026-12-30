"""
coach.py
The coach. Replaces the old form rules + feedback engine.

How it thinks, like a real coach would:
  1. Compare the player to what pros actually do (models/pro_ranges.json), not to made-up numbers.
  2. Ignore anything small enough to just be camera noise, or that the video didnt show.
  3. Look across all the swings. One bad swing is a bad swing, a pattern is a habit.
  4. Find the likely root. Power goes ground -> legs -> hips -> shoulders -> arm, so if the
     legs and the arm are both off, fix the legs first and see what happens.
  5. Say one good thing, ONE thing to work on, and how to practice it.

The words come from this file, so it can never make up something it didnt measure.
"""
import json
from pathlib import Path

RANGES = Path(__file__).resolve().parent.parent / "models" / "pro_ranges.json"

# what we check for each shot, from the ground up. order = which one is more likely the root
# "low" = too little of it is the problem, "high" = too much of it is
CHECKS = {
    "forehand": [("knee_bend", "high"), ("hip_turn", "low"), ("off_arm", "low"), ("shoulder_turn", "low"),
                 ("contact_height", "low"), ("head_move", "high"), ("finish_height", "low")],
    "backhand": [("knee_bend", "high"), ("hip_turn", "low"), ("shoulder_turn", "low"),
                 ("contact_height", "low"), ("head_move", "high")],
    "serve": [("knee_bend", "high"), ("hip_turn", "low"), ("off_arm", "low"), ("shoulder_turn", "low"),
              ("elbow_contact", "low")],
}

# how to talk about each one. good = said when it's a strength
WORDS = {
    "knee_bend": {
        "good": "You're getting down low and using your legs. That's where easy power comes from.",
        "issue": "you're staying pretty upright",
        "why": "When your legs stay straight, your arm has to make all the power by itself. That's tiring, and it makes your timing harder.",
        "cue": "Sit into it before you swing, like you're about to jump.",
        "drill": ("Sit, then swing", "Drop into a small squat, hold for one second, then swing up out of it. Do 3 sets of 10 without a ball, then 10 with an easy drop feed."),
        "unit": "knee angle", "fmt": "{:.0f}°", "smaller_is_more": True},
    "hip_turn": {
        "good": "Your hips are really turning into the shot, so your whole body is helping you.",
        "issue": "your hips aren't turning much",
        "why": "Your hips connect your legs to your upper body. If they stay quiet, the power from your legs never reaches the racket.",
        "cue": "Show your back pocket to the net, then turn your belt buckle to the target.",
        "drill": ("Belt buckle turns", "No racket, hands on your hips. Turn your hips back, then through until your belt buckle faces the net. 20 slow ones, then 10 with your racket."),
        "unit": "hip turn", "fmt": "{:.0f}°"},
    "off_arm": {
        "good": "Your non-hitting arm is up and working, which helps your timing and balance.",
        "issue": "your non-hitting arm is dropping early",
        "why": "That arm does more than balance you. Keeping it up helps your shoulders turn and gives you something to line the ball up with.",
        "cue": "Point at the ball with your free hand and leave it up a beat longer than feels natural.",
        "drill": ("Point and hold", "Have someone toss you easy balls. Point at each one with your free hand until just before you swing. 3 sets of 10."),
        "unit": "free hand height above your hips", "fmt": "height"},
    "shoulder_turn": {
        "good": "Great shoulder turn. You're loading up early instead of just using your arm.",
        "issue": "your shoulders aren't turning very far",
        "why": "A bigger turn gives your racket more room to speed up, so you can swing smoother and still hit harder.",
        "cue": "Turn until your chin is over your front shoulder before the ball gets to you.",
        "drill": ("Racket across the chest", "Hug your racket across your chest and turn until the tip points at the net. Hold for a second, then unwind. 20 slow turns before you play."),
        "unit": "shoulder turn", "fmt": "{:.0f}°"},
    "contact_height": {
        "good": "You're meeting the ball at a nice height.",
        "issue": "you're hitting the ball low",
        "why": "When the ball drops too far, you have to lift it over the net, so it's hard to swing out and hit through it.",
        "cue": "Move your feet early and catch it at the top of the bounce, around waist height.",
        "drill": ("Catch it high", "Have someone feed you. Before you hit any, catch 10 balls out in front at waist height. Then hit 20 from that same spot."),
        "unit": "contact height above your hips", "fmt": "height"},
    "elbow_contact": {
        "good": "You're reaching up nicely, with a long arm at contact.",
        "issue": "your arm is still bent when you hit the ball",
        "why": "Hitting with a bent arm means a lower contact point, so there's less room over the net and less racket speed.",
        "cue": "Toss a little higher and reach like you're grabbing something off the top shelf.",
        "drill": ("Top shelf reach", "Stand by a fence and hold your racket at the highest point you can reach. Remember that spot. Serve 3 sets of 8 trying to touch it every time."),
        "unit": "arm angle at contact", "fmt": "{:.0f}°"},
    "head_move": {
        "good": "Your head stays nice and still through the hit. That's a big part of clean contact.",
        "issue": "your head is moving a lot as you hit",
        "why": "When your head moves, your eyes and shoulders go with it, and that's when you mishit.",
        "cue": "Keep looking at the spot where you hit the ball until your swing is finished.",
        "drill": ("Freeze your eyes", "After each hit, keep looking at the contact spot and say \"one\" out loud before you look up. 3 sets of 10."),
        "unit": "head movement", "fmt": "ratio"},
    "finish_height": {
        "good": "You're finishing your swing all the way up.",
        "issue": "you're cutting your swing short",
        "why": "Stopping early means you're slowing down before you hit the ball, which costs you spin and control.",
        "cue": "Finish with your elbow pointing at your target.",
        "drill": ("Hold your finish", "Hit 10 balls and freeze at the end of every swing for 2 seconds. Check that your hand ended up around shoulder height."),
        "unit": "finish height above your hips", "fmt": "height"},
}

# a serve needs different words for some of these
SERVE_WORDS = {
    "off_arm": {
        "good": "Your tossing arm goes all the way up and stays there. That sets up the whole serve.",
        "issue": "your tossing arm isn't getting up high enough, or it's dropping early",
        "why": "When that arm drops, your chest drops with it, so you end up hitting down on the ball instead of up at it.",
        "cue": "Let go of the ball, then keep reaching like you're going to catch it.",
        "drill": ("Toss and freeze", "Toss the ball and leave your arm straight up until the ball lands. Don't swing. Do 15, then hit 10 serves keeping that same feeling.")},
    "knee_bend": {
        "cue": "Bend your knees as the ball goes up, then push up at it.",
        "drill": ("Bend, then jump", "Without a ball, get to your trophy pose with your knees bent, hold for one second, then push up and swing. Do 3 sets of 8, then 10 real serves.")},
    "shoulder_turn": {"cue": "Show your back to the net a little before you go up for the ball."},
}

# if both of these are off, the first is probably causing the second
LEADS_TO = {
    "knee_bend": "With your legs doing more, {others} should get easier too, so let's not chase that yet.",
    "hip_turn": "Once your hips get going, {others} should start to follow, so we'll leave that for now.",
    "off_arm": "Fixing this usually helps with {others} too, so start here.",
    "shoulder_turn": "A bigger turn should help with {others} too, so start here.",
}
SHORT = {"knee_bend": "your knee bend", "hip_turn": "your hip turn", "off_arm": "your free arm", "shoulder_turn": "your shoulder turn",
         "contact_height": "your contact point", "elbow_contact": "your reach", "head_move": "keeping your head still", "finish_height": "your finish"}


def words_for(name, shot):
    return {**WORDS[name], **(SERVE_WORDS.get(name, {}) if shot == "serve" else {})}


def load_ranges():
    return json.loads(RANGES.read_text())


def judge(value, r, bad):
    """
    How far past the pro range this is, in units of camera noise. 0 = fine.
    Has to be past the edge by more than the noise before we say anything.
    """
    gap = (r["low"] - value) if bad == "low" else (value - r["high"])
    return max(0.0, gap / r["noise"] - 1.0)


def review(shot, swings, ranges=None):
    """
    Look at every swing of one shot together.
    swings = list of measure() results. Returns the facts, no words yet.
    """
    ranges = (ranges or load_ranges())[shot]
    issues, strengths, unseen = [], [], []
    for order, (name, bad) in enumerate(CHECKS[shot]):
        vals = [s[name] for s in swings if s.get(name) is not None]
        if not vals:
            unseen.append(name)
            continue
        r = ranges[name]
        off = [judge(v, r, bad) for v in vals]
        often = sum(o > 0 for o in off) / len(off)
        fact = {"name": name, "order": order, "value": round(sorted(vals)[len(vals) // 2], 2), "pro_low": r["low"],
                "pro_mid": r["mid"], "pro_high": r["high"], "often": round(often, 2), "swings": len(vals), "size": round(sum(off) / len(off), 2)}
        if often > 0.5:
            issues.append(fact)
        elif often == 0 and (fact["value"] >= r["mid"] if bad == "low" else fact["value"] <= r["mid"]):
            strengths.append(fact)
    # root first: closest to the ground, unless it's tiny next to the biggest problem
    big = max((i["size"] for i in issues), default=0)
    issues.sort(key=lambda i: (i["size"] < 0.25 * big, i["order"]))
    return {"shot": shot, "swings": len(swings), "issues": issues, "strengths": strengths, "unseen": unseen}


def compare_line(f):
    """The player's number next to the pros', in words people actually use."""
    w = WORDS[f["name"]]
    v, lo, hi = f["value"], f["pro_low"], f["pro_high"]
    if w["fmt"] == "ratio":
        return f"Your head moved about {v / f['pro_mid']:.1f} times as much as a typical pro's."
    if w["fmt"] == "height":
        # 0% = hips, 100% = shoulders, more than 100% = above the shoulders
        what = w["unit"].split(" above")[0]
        say = lambda x: f"{100 * x:.0f}%"
        return f"If your hips are 0% and your shoulders are 100%, your {what} was about {say(v)}. Most of the pros I compared you to were between {say(lo)} and {say(hi)}."
    show = lambda x: w["fmt"].format(x)
    note = " (a smaller number means more bend)" if w.get("smaller_is_more") else ""
    return f"Your {w['unit']} was about {show(v)}. Most of the pros I compared you to were between {show(lo)} and {show(hi)}{note}."


def progress_line(facts, last):
    """What changed on the thing they were working on last time."""
    if not last or not last.get("focus"):
        return None
    name = last["focus"]
    now = next((i for i in facts["issues"] if i["name"] == name), None)
    if now is None:
        if name in facts["unseen"]:
            return f"I couldn't see {SHORT[name]} well enough this time to compare it with last time."
        return f"Last time we worked on {SHORT[name]}, and it's looking good now. Nice work, that took practice."
    if now["size"] < 0.7 * last.get("size", 0):
        return f"{SHORT[name].capitalize()} is getting better since last time. It's not all the way there, but it's moving."
    return f"We're still working on {SHORT[name]} from last time. That's normal. Habits take a while."


def talk(facts, last=None):
    """Turn the facts into what a coach would say."""
    shot, n = facts["shot"], facts["swings"]
    out = []
    p = progress_line(facts, last)
    if p:
        out.append(p)
    # praise only for something that's really good, and never the thing we're about to fix
    if facts["strengths"]:
        best = min(facts["strengths"], key=lambda f: (last or {}).get("praised") == f["name"])
        out.append(words_for(best["name"], shot)["good"])
        facts["praised"] = best["name"]
    if not facts["issues"]:
        if len(facts["unseen"]) > len(CHECKS[shot]) / 2:
            out.append("I couldn't see enough of your swing to give you real advice. Start recording a couple of seconds before you swing, and keep your whole body in the frame.")
        else:
            out.append(f"I don't see anything in your {shot} I'd change right now. What I can measure is in the same range as the pros. I can't see your grip, your racket face or where the ball goes though, so a coach may still catch something I can't.")
            out.append("That's only one swing, so film 5 or more next time to be sure." if n == 1 else "Try filming again when you're tired. That's when habits slip.")
        return "\n\n".join(out)

    # stick with last time's focus until it's fixed, instead of jumping around
    main = next((i for i in facts["issues"] if i["name"] == (last or {}).get("focus")), facts["issues"][0])
    facts["focus"] = main
    # things further up the chain, which this one could be causing
    rest = [i for i in facts["issues"] if i["order"] > main["order"]]
    w = words_for(main["name"], shot)
    again = main["name"] == (last or {}).get("focus")
    if n == 1:
        lead = f"The one thing I'd {'keep working' if again else 'work'} on is that {w['issue']}."
    else:
        k = round(main["often"] * main["swings"])
        seen = f"both of your {shot}s" if k == main["swings"] == 2 else f"all {k} of your {shot}s" if k == main["swings"] else f"{k} of your {main['swings']} {shot}s"
        lead = f"The one thing I'd {'keep working' if again else 'work'} on is that {w['issue']}. I saw it on {seen}."
    out.append(f"{lead} {w['why']}")
    out.append(compare_line(main))
    out.append(f"Think about this: {w['cue']}")
    out.append(f"Try this: {w['drill'][0]}. {w['drill'][1]}")
    if rest and main["name"] in LEADS_TO:
        names = [SHORT[r["name"]] for r in rest[:2]]
        line = LEADS_TO[main["name"]].format(others=" and ".join(names))
        out.append(line.replace("chase that", "chase those").replace("leave that", "leave those") if len(names) > 1 else line)
    if n == 1:
        out.append("I'm only going off one swing, so film 5 or more next time and I can tell you if it's a habit or just that one.")
    return "\n\n".join(out)
