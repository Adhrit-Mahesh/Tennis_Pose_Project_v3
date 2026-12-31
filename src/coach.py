"""
coach.py
The coach. Replaces the old form rules + feedback engine.

How it thinks, like a real coach would:
  1. Compare the player to what pros actually do (models/pro_ranges.json), not to made-up numbers.
  2. Ignore anything small enough to just be camera noise, or that the video didnt show.
  3. Judge the video as a whole. One bad swing is a bad swing, a pattern is a habit, so with
     5 or more swings it takes less to call something a problem than it does with one.
  4. Find the likely root. Power goes ground -> legs -> hips -> shoulders -> arm, so if the
     legs and the arm are both off, fix the legs first and see what happens.
  5. Start with the big picture: what to work on and what's already good. Then pick ONE thing
     to start with, and how to practice it.
  6. Point out swings that weren't like the player's others. A few lazy ones in a good
     set would never show up in the average, but a coach watching would notice.

The words come from this file, so it can never make up something it didnt measure.
"""
import json
from pathlib import Path

RANGES = Path(__file__).resolve().parent.parent / "models" / "pro_ranges.json"

# what we check for each shot, from the ground up. order = which one is more likely the root
# "low" = too little of it is the problem, "high" = too much of it is
CHECKS = {
    "forehand": [("knee_bend", "high"), ("hip_turn", "low"), ("off_arm", "low"), ("off_arm_back", "low"), ("shoulder_turn", "low"),
                 ("racket_back", "low"), ("contact_height", "low"), ("head_move", "high"), ("turn_through", "low"), ("finish_height", "low")],
    "backhand": [("knee_bend", "high"), ("hip_turn", "low"), ("shoulder_turn", "low"), ("racket_back", "low"),
                 ("contact_height", "low"), ("head_move", "high"), ("finish_height", "low")],
    "serve": [("knee_bend", "high"), ("leg_drive", "low"), ("hip_turn", "low"), ("off_arm", "low"), ("shoulder_turn", "low"),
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
    "racket_back": {
        "good": "You're getting the racket back nice and far, so it has room to speed up.",
        "issue": "you're not taking the racket back far enough",
        "why": "A short takeback gives the racket less room to speed up, so you end up muscling the ball instead of swinging through it.",
        "cue": "Get your hitting hand back behind your body before the ball bounces.",
        "drill": ("Early and back", "Have someone drop or toss you balls. Say \"back\" out loud and have your racket all the way back before the bounce, then swing. 3 sets of 10."),
        "unit": "hand", "fmt": "behind"},
    "off_arm_back": {
        "good": "Your free arm comes across with your turn, so your whole upper body is loading together.",
        "issue": "your free arm isn't coming back with your turn",
        "why": "If that arm just stays in front, your shoulders can't finish turning, so you lose some of your load before you even swing.",
        "cue": "Keep your free hand on the racket as you turn, then let it stretch across toward the side fence.",
        "drill": ("Hands together", "Start your takeback with both hands on the racket. Don't let go until your shoulders are fully turned, then reach your free arm across. 20 shadow swings, then 10 balls."),
        "unit": "free hand", "fmt": "behind"},
    "turn_through": {
        "good": "You keep turning after you hit the ball, so you're swinging all the way through it.",
        "issue": "your body stops turning when you hit the ball",
        "why": "When your shoulders stop at contact, your arm has to slow down with them. That costs you power, and it's hard on your arm.",
        "cue": "Keep turning until your hitting shoulder points at the net.",
        "drill": ("Shoulder swap", "Before the swing your front shoulder points at the net. After it, your hitting shoulder should. Hold that finish for 2 seconds. 3 sets of 10."),
        "unit": "shoulder turn after contact", "fmt": "{:.0f}°"},
    "leg_drive": {
        "good": "You're really pushing up with your legs, which is where a lot of serve power comes from.",
        "issue": "you're not pushing up with your legs",
        "why": "If your legs don't straighten into the hit, the serve is all arm, and you meet the ball lower than you could.",
        "cue": "Bend, then push the ground away as you go up to the ball.",
        "drill": ("Bend and jump", "Without a ball, get to your trophy pose with your knees bent, then jump straight up as you swing. Do 3 sets of 8, then 10 real serves with the same push."),
        "unit": "leg push", "fmt": "{:.0f}°"},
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
         "racket_back": "your takeback", "off_arm_back": "your free arm", "turn_through": "your follow-through", "leg_drive": "your leg push",
         "contact_height": "your contact point", "elbow_contact": "your reach", "head_move": "keeping your head still", "finish_height": "your finish"}


# how to say one swing had less (or more) of this than the player's others
DIFFERENT = {"knee_bend": "your legs were straighter", "hip_turn": "your hips turned less", "off_arm": "your free arm was lower",
             "shoulder_turn": "your shoulders turned less", "contact_height": "you hit the ball lower", "elbow_contact": "your arm was more bent",
             "racket_back": "your takeback was shorter", "off_arm_back": "your free arm didn't come back as far",
             "turn_through": "you didn't turn through as much", "leg_drive": "you didn't push up with your legs",
             "head_move": "your head moved more", "finish_height": "your finish was lower"}


# footwork, from feet.py. {swings} becomes "swing 3" or "swings 3 and 4"
FEET_WORDS = {
    "feet_moved": {
        "issue": "Your feet barely moved on {swings}. You moved them a lot more on your others.",
        "why": "When your feet stop, you end up reaching for the ball instead of getting behind it.",
        "cue": "Take a few quick little steps before every ball, even an easy one.",
        "drill": ("Never flat-footed", "Have someone feed you 10 balls. Take at least three small steps before each one. If your feet were still, that ball doesn't count.")},
    "jump": {
        "issue": "You didn't push up off the ground on {swings}, and you did on your others.",
        "why": "Without that push, your arm has to do all the work and you hit the ball lower.",
        "cue": "Bend your knees, then push the ground away as you swing up.",
        "drill": ("Jump and reach", "No ball. Go through your toss motion, bend, then jump and reach as high as you can. Do 10, then serve 10 with the same push.")},
    "leg_lift": {
        "issue": "One of your legs kicked up a lot more than usual on {swings}. It looks like you hopped or lost your balance.",
        "why": "That usually means the toss made you lean, or you were falling to one side as you hit.",
        "cue": "Land on your front foot and hold it for a second.",
        "drill": ("Stick the landing", "Hit 10 serves. After each one, freeze on your front foot for two seconds. If you wobble, take a little off the next one.")},
}


def words_for(name, shot):
    return {**WORDS[name], **(SERVE_WORDS.get(name, {}) if shot == "serve" else {})}


def load_ranges():
    return json.loads(RANGES.read_text())


SLACK = 1.5       # how far past the pro range, in noise, before it counts
HABIT_SLACK = 1.0 # same, but with enough swings that camera noise mostly evens out
HABIT = 5         # that many swings
NEAR_EDGE = 0.6   # 0 = like a typical pro, 1 = at the edge of the pro range. past this, it's worth working on


def judge(value, pros, bad, slack=SLACK):
    """
    How far past the pro range this is, in units of camera noise. 0 = fine.
    Has to be past the edge by more than the noise before we say anything.
    """
    gap = (pros["low"] - value) if bad == "low" else (value - pros["high"])
    return max(0.0, gap / pros["noise"] - slack)


def odd_swings(shot, swings, numbers, ranges):
    """
    Swings that were worse than this player's own normal. Either by a lot more than camera
    noise, or by a bit more than it and outside of what pros do.
    One strange number on one swing could be bad tracking, so it takes more than that:
    a swing has to be off in two ways, or share its problem with two swings that are.
    If there are none like that, two swings that are off in the same way count too.
    Returns {"swings": [numbers], "names": [what was off, root first]} or None.
    """
    # one and two-handed backhands are different swings. only compare the kind they hit most
    hands = [swing.get("one_handed") for swing in swings]
    usual_kind = max(set(hands), key=hands.count)
    swings, numbers = zip(*[(swing, number) for swing, number in zip(swings, numbers) if swing.get("one_handed") == usual_kind])
    off = {}
    for name, bad in CHECKS[shot]:
        vals = [(number, swing[name]) for number, swing in zip(numbers, swings) if swing.get(name) is not None]
        if len(vals) < 5:
            continue
        pros, usual = ranges[name], sorted(value for _, value in vals)[len(vals) // 2]
        sign = 1 if bad == "high" else -1
        edge = pros["high"] if bad == "high" else pros["low"]
        worse = lambda value: sign * (value - usual) / pros["noise"]
        off[name] = {number for number, value in vals if sign * (value - pros["mid"]) > 0 and (worse(value) > 2.5 or (worse(value) > 1.25 and sign * (value - edge) > 0))}
    ways = {number: [name for name in off if number in off[name]] for number in numbers}
    clear = {number for number in numbers if len(ways[number]) >= 2}
    odd = [number for number in numbers if number in clear or any(len(off[name] & clear) >= 2 for name in ways[number])]
    odd = odd or [number for number in numbers if any(len(off[name]) >= 2 for name in ways[number])]
    if not odd or len(odd) > len(numbers) / 2:
        return None
    names = [name for name in off if sum(number in off[name] for number in odd) >= max(1, len(odd) / 2)]
    return {"swings": odd, "names": names or ways[odd[0]]}


def review(shot, swings, ranges=None, numbers=None):
    """
    Look at every swing of one shot together.
    swings = list of measure() results. numbers = which swing in the video each one was.
    Returns the facts, no words yet.
    """
    ranges = (ranges or load_ranges())[shot]
    issues, near, strengths, unseen = [], [], [], []
    for order, (name, bad) in enumerate(CHECKS[shot]):
        vals = [swing[name] for swing in swings if swing.get(name) is not None]
        if not vals:
            unseen.append(name)
            continue
        pros = ranges[name]
        many = len(vals) >= HABIT
        off = [judge(value, pros, bad, HABIT_SLACK if many else SLACK) for value in vals]
        often = sum(amount > 0 for amount in off) / len(off)
        fact = {"name": name, "order": order, "value": round(sorted(vals)[len(vals) // 2], 2), "pro_low": pros["low"],
                "pro_mid": pros["mid"], "pro_high": pros["high"], "often": round(often, 2), "swings": len(vals), "size": round(sum(off) / len(off), 2)}
        edge = pros["low"] if bad == "low" else pros["high"]
        fact["toward_edge"] = round((fact["value"] - pros["mid"]) / (edge - pros["mid"]), 2)
        if often > 0.5:
            issues.append(fact)
        elif many and fact["toward_edge"] > NEAR_EDGE:
            near.append(fact)
        elif often <= (0.1 if many else 0) and fact["toward_edge"] <= 0:
            strengths.append(fact)
    # root first: closest to the ground, unless it's tiny next to the biggest problem
    big = max((issue["size"] for issue in issues), default=0)
    issues.sort(key=lambda issue: (issue["size"] < 0.25 * big, issue["order"]))
    near.sort(key=lambda issue: (issue["toward_edge"] <= 1, issue["order"]))
    return {"shot": shot, "swings": len(swings), "issues": issues, "near": near, "strengths": strengths, "unseen": unseen,
            "odd": odd_swings(shot, swings, numbers or list(range(1, len(swings) + 1)), ranges)}


def compare_line(fact):
    """The player's number next to the pros', in words people actually use."""
    words = WORDS[fact["name"]]
    value, lo, hi = fact["value"], fact["pro_low"], fact["pro_high"]
    if words["fmt"] == "ratio":
        return f"Your head moved about {value / fact['pro_mid']:.1f} times as much as a typical pro's."
    if words["fmt"] == "behind":
        say = lambda number: f"{100 * number:.0f}%"
        return f"Your {words['unit']} got about {say(value)} of your torso's length behind {'your body' if fact['name'] == 'racket_back' else 'your chest'}. Most of the pros I compared you to were between {say(lo)} and {say(hi)}."
    if words["fmt"] == "height":
        # 0% = hips, 100% = shoulders, more than 100% = above the shoulders
        what = words["unit"].split(" above")[0]
        say = lambda number: f"{100 * number:.0f}%"
        return f"If your hips are 0% and your shoulders are 100%, your {what} was about {say(value)}. Most of the pros I compared you to were between {say(lo)} and {say(hi)}."
    show = lambda number: words["fmt"].format(number)
    note = " (a smaller number means more bend)" if words.get("smaller_is_more") else ""
    return f"Your {words['unit']} was about {show(value)}. Most of the pros I compared you to were between {show(lo)} and {show(hi)}{note}."


def short_compare(fact):
    """The same thing in a few words, for the overall list."""
    bar, words = bar_for(fact), WORDS[fact["name"]]
    if words["fmt"] == "ratio":
        return f"Your head moves about {bar['you']} times as much as a typical pro's."
    if words["fmt"] == "behind":
        hand, body = ("hitting hand", "body") if fact["name"] == "racket_back" else ("free hand", "chest")
        got = f"got {bar['you']}% of your torso's length behind your {body}" if bar["you"] > 5 else f"didn't really get behind your {body}"
        return f"Your {hand} {got}. Typical pro: {bar['mid']}%."
    where = " (hips are 0%, shoulders are 100%)" if words["fmt"] == "height" else " (smaller is deeper)" if words.get("smaller_is_more") else ""
    unit = words["unit"].split(" above")[0] if words["fmt"] == "height" else words["unit"]
    return f"Your {unit}: {bar['you']}{bar['unit']}. Typical pro: {bar['mid']}{bar['unit']}{where}."


def overall(facts):
    """The whole video in a few lines: what to work on, most important first, and what's already good."""
    shot = facts["shot"]
    item = lambda fact, more="": {"cue": words_for(fact["name"], shot)["cue"], "why": short_compare(fact) + more}
    # habits first, then a few swings where the feet stopped, then the small stuff
    work = [item(fact) for fact in facts["issues"]]
    work += [item(fact, " Just past the edge of what most pros do.") for fact in facts["near"] if fact["toward_edge"] > 1]
    work += [{"cue": FEET_WORDS[fact["name"]]["cue"], "why": feet_line(fact)} for fact in facts.get("feet") or []]
    work += [item(fact, " That's in the pro range, but near the edge.") for fact in facts["near"] if fact["toward_edge"] <= 1]
    busy = {SHORT[fact["name"]] for fact in facts["issues"] + facts["near"]}
    good = [name for name in dict.fromkeys(SHORT[fact["name"]] for fact in facts["strengths"]) if name not in busy]
    return {"work": work[:3], "good": good[:4]}


def bar_for(fact):
    """The same comparison as numbers, so the web page can draw it."""
    fmt = WORDS[fact["name"]]["fmt"]
    scale, unit = {"ratio": (1 / fact["pro_mid"], "x"), "height": (100, "%"), "behind": (100, "%")}.get(fmt, (1, "°"))
    show = lambda value: round(value * scale, 1) if unit == "x" else round(value * scale)
    return {"you": show(fact["value"]), "low": show(fact["pro_low"]), "high": show(fact["pro_high"]), "mid": show(fact["pro_mid"]), "unit": unit}


def join(words):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def odd_line(odd):
    """Which swings were different, and how."""
    numbers = [str(number) for number in odd["swings"]]
    ways = join([DIFFERENT[name] for name in odd["names"][:3]])
    ways = ways.replace(f"{DIFFERENT['off_arm']} and {DIFFERENT['off_arm_back']}", "your free arm was lower and didn't come back as far")
    return f"Swing{'s' if len(numbers) > 1 else ''} {join(numbers)} {'weren' if len(numbers) > 1 else 'wasn'}'t like your others: {ways}."


def feet_line(fact):
    numbers = [str(number) for number in fact["swings"]]
    return FEET_WORDS[fact["name"]]["issue"].format(swings=f"swing{'s' if len(numbers) > 1 else ''} {join(numbers)}")


def progress_line(facts, last):
    """What changed on the thing they were working on last time."""
    if not last or not last.get("focus"):
        return None
    name = last["focus"]
    now = next((issue for issue in facts["issues"] + facts["near"] if issue["name"] == name), None)
    if now is None:
        if name in facts["unseen"]:
            return f"I couldn't see {SHORT[name]} well enough this time to compare it with last time."
        return f"Last time we worked on {SHORT[name]}, and it's looking good now. Nice work, that took practice."
    if now["size"] < 0.7 * last.get("size", 0):
        return f"{SHORT[name].capitalize()} is getting better since last time. It's not all the way there, but it's moving."
    return f"We're still working on {SHORT[name]} from last time. That's normal. Habits take a while."


def coach(facts, last=None):
    """
    Turn the facts into what a coach would say, as a list of labeled parts.
    kind is one of: overall, progress, praise, clear, fix, compare, cue, drill, later, odd, feet, note
    The web page uses the labels to lay it out. talk() just reads it top to bottom.
    """
    shot, count = facts["shot"], facts["swings"]
    feet = facts.get("feet") or []
    out = []
    say = lambda kind, text, **more: out.append({"kind": kind, "text": text, **more})

    whole = overall(facts)
    if whole["work"] and count > 1:
        lines = [f"{i}. {item['cue']} {item['why']}" for i, item in enumerate(whole["work"], 1)]
        text = "What to work on\n" + "\n".join(lines)
        if whole["good"]:
            text += f"\n\nWhat's already good: {join(whole['good'])}."
        say("overall", text, **whole)
    progress = progress_line(facts, last)
    if progress:
        say("progress", progress)
    # praise only for something that's really good, and never the thing we're about to fix
    if facts["strengths"]:
        best = min(facts["strengths"], key=lambda fact: (last or {}).get("praised") == fact["name"])
        if not (count > 1 and whole["work"] and whole["good"]):   # the overall part already said what's good
            say("praise", words_for(best["name"], shot)["good"])
        facts["praised"] = best["name"]
    habit = facts["near"] and facts["near"][0]["toward_edge"] > 1
    if not facts["issues"] and feet and not habit:
        # the rest looks fine, so the feet are the thing to fix
        words = FEET_WORDS[feet[0]["name"]]
        say("fix", f"The thing to work on is your feet. {feet_line(feet[0])} {words['why']}")
        say("cue", words["cue"])
        say("drill", words["drill"][1], title=words["drill"][0])
        for fact in feet[1:]:
            say("feet", f"{feet_line(fact)} {FEET_WORDS[fact['name']]['why']}")
        if facts["odd"]:
            say("odd", odd_line(facts["odd"]))
        return out
    if not facts["issues"] and facts["near"]:
        # nothing is way off, so start with whatever is furthest from a typical pro
        main = next((i for i in facts["near"] if i["name"] == (last or {}).get("focus")), facts["near"][0])
        facts["focus"] = main
        words = words_for(main["name"], shot)
        say("fix", f"Nothing in your {shot} is way off from the pros. The best thing to work on next is that {words['issue']}. {words['why']}")
        say("compare", compare_line(main), bar=bar_for(main))
        say("cue", words["cue"])
        say("drill", words["drill"][1], title=words["drill"][0])
        for fact in feet:
            say("feet", f"{feet_line(fact)} {FEET_WORDS[fact['name']]['why']}")
        if facts["odd"] and set(facts["odd"]["names"]) - {main["name"]}:
            say("odd", odd_line(facts["odd"]))
        return out
    if not facts["issues"] and facts["odd"]:
        # nothing wrong overall, so the thing to fix is the swings that slipped
        words = words_for(facts["odd"]["names"][0], shot)
        say("fix", f"Most of your {shot}s looked solid, so the thing to work on is doing it every time. {odd_line(facts['odd'])} {words['why']}")
        say("cue", words["cue"])
        say("drill", words["drill"][1], title=words["drill"][0])
        return out
    if not facts["issues"]:
        if len(facts["unseen"]) > len(CHECKS[shot]) / 2:
            say("note", "I couldn't see enough of your swing to give you real advice. Start recording a couple of seconds before you swing, and keep your whole body in the frame.")
        else:
            say("clear", f"I don't see anything in your {shot} I'd change right now. What I can measure is in the same range as the pros. I can't see your grip, your racket face or where the ball goes though, so a coach may still catch something I can't.")
            say("note", "That's only one swing, so film 5 or more next time to be sure." if count == 1 else "Try filming again when you're tired. That's when habits slip.")
        return out

    # stick with last time's focus until it's fixed, instead of jumping around
    main = next((i for i in facts["issues"] if i["name"] == (last or {}).get("focus")), facts["issues"][0])
    facts["focus"] = main
    # things further up the chain, which this one could be causing
    rest = [i for i in facts["issues"] if i["order"] > main["order"]]
    words = words_for(main["name"], shot)
    again = main["name"] == (last or {}).get("focus")
    lead = f"The one thing I'd {'keep working' if again else 'work'} on is that {words['issue']}."
    if count > 1:
        times = round(main["often"] * main["swings"])
        seen = f"both of your {shot}s" if times == main["swings"] == 2 else f"all {times} of your {shot}s" if times == main["swings"] else f"{times} of your {main['swings']} {shot}s"
        lead += f" I saw it on {seen}."
    say("fix", f"{lead} {words['why']}")
    say("compare", compare_line(main), bar=bar_for(main))
    say("cue", words["cue"])
    say("drill", words["drill"][1], title=words["drill"][0])
    if rest and main["name"] in LEADS_TO:
        names = [SHORT[other["name"]] for other in rest[:2]]
        line = LEADS_TO[main["name"]].format(others=" and ".join(names))
        say("later", line.replace("chase that", "chase those").replace("leave that", "leave those") if len(names) > 1 else line)
    for fact in feet:
        say("feet", f"{feet_line(fact)} {FEET_WORDS[fact['name']]['why']} {FEET_WORDS[fact['name']]['cue']}")
    # don't say the same thing twice
    if facts["odd"] and set(facts["odd"]["names"]) - {main["name"]}:
        say("odd", f"{odd_line(facts['odd'])} Watch {'it' if len(facts['odd']['swings']) == 1 else 'them'} back and see if you can tell what changed.")
    if count == 1:
        say("note", "I'm only going off one swing, so film 5 or more next time and I can tell you if it's a habit or just that one.")
    return out


def talk(parts):
    """The coach's words as plain text, for the terminal."""
    lines = []
    for part in parts:
        if part["kind"] == "cue":
            lines.append(f"Think about this: {part['text']}")
        elif part["kind"] == "drill":
            lines.append(f"Try this: {part['title']}. {part['text']}")
        else:
            lines.append(part["text"])
    return "\n\n".join(lines)
