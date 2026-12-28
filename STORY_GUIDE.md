# Dastak-e-Darr — storytelling guide

Page: @dastak_e_darr (Instagram). Audience: Indian viewers, Hindi. Niche: original Hindi horror and mystery stories.
Goal: every reel must feel worth watching to the end, and make the viewer want the next one.

## Format
- 45–60 seconds of narration, 9–11 lines, one Hindi sentence (or two short ones) per line.
- Simple spoken Hindi, the way people tell stories at night. Avoid heavy Sanskrit or Urdu words.
- Series of 3 parts per story (Part 1 setup, Part 2 escalation, Part 3 twist and ending), then a new story.
  A one-part standalone story is fine once in a while for variety.

## What keeps people watching
1. **Hook in the first line (first 3 seconds).** Start with a strange fact, a question or a moment of danger,
   never with background. Good: "उस हाइवे पर रात 2 बजे लिफ़्ट मांगने वाली औरत असल में कौन थी?"
   Part 2/3 open with a one-line recap that itself feels tense.
2. **One concrete, specific detail per scene** (a wet footprint, a stopped clock at 3:17, the smell of
   jasmine, a name written in the dust). Specific details feel real; vague "डरावनी चीज़" feels boring.
3. **Escalate every 2–3 lines.** Each beat must raise the stakes: sound → sight → touch → it knows your name.
4. **A twist the viewer didn't expect** in Part 3 — but one that makes sense looking back (plant a clue in Part 1).
5. **End every part on a cliffhanger** + a follow call to action ("भाग 3 के लिए अभी फ़ॉलो करें").
6. **Indian settings and folklore** people recognise: villages, havelis, highways, trains, hostels, old wells,
   peepal trees, cremation grounds, temple bells, anklet sounds, Bihar/UP/Rajasthan towns, monsoon nights.
7. **Vary the formula** across series: rotate settings (village, city, highway, train, hostel, office),
   protagonists (student, driver, newly married couple, security guard, grandmother), and ghost types
   (wronged bride, lost child, cursed object, time loop, someone who is already dead and doesn't know).
8. **Share line in every caption** (approved by Shubham 28 Dec 2026, from reel 27): put one line asking people to share,
   just before the follow line, e.g. "उस दोस्त को भेजें जो रात में अकेले सोता है 👀". Vary the wording to fit the story.
9. Keep recurring brand motif: a **knock (दस्तक)** at a key moment whenever it fits naturally.

## Clarity first (viewer feedback: stories must be easy to follow on one watch)
- **No surprise characters.** Every person must be introduced with their relation to the main character the
  first time they appear: "रामू की दादी", "रामू की बड़ी बहन सीमा", "गाँव के बूढ़े बाबा". Never just "दादी" or "दीदी".
- **At most 3 characters per part** (main character + 2). Prefer reusing characters already introduced in the series.
- **Tell it in order.** Events happen in time order; avoid flashbacks. If the past must be told, one character tells it
  in plain words ("पचास साल पहले...").
- **One idea per line.** Each line says one clear thing. Short sentences, everyday words.
- **Part 2/3 recap** must say who the main character is and what just happened, in one simple line.
- **The twist must be stated plainly** in one sentence so nobody misses it.
- Before rendering, re-read the script as a first-time viewer: "Would someone who never saw Part 1 understand who is
  who?" If not, simplify.

## Rules
- Always original stories. Do not retell famous creepypastas, films or web series plots.
- No gore, no self-harm, no violence against children, nothing sexual. Fear comes from suspense, not blood.
- Real places may be used only as settings for clearly fictional legends; never accuse real people or real communities.
- No religious mockery. Temples, bells, prayers can be part of the atmosphere respectfully.

## Pronunciation (the voice model reads Hindi imperfectly)
- Write a halant (्) in the `tts` text where spoken Hindi drops the inner "a":
  कह्ते, पह्ले, चेह्रा, काँप्ते, रख्ते, सम्झा. The `text` (subtitle) keeps normal spelling.
- Before rendering, run the pronunciation audit (see CLAUDE.md) and fix every flagged word.
- `toolkit/make_reel.py` auto-fixes: गाँव, कुआँ, इंतज़ार, and all chandrabindu words.

## No-intro test (from 8 Dec 2026, Dastak only)
Average watch time is only 5-12 s, and the 1.8 s logo/knock intro used part of it before any words. For the next 3 Dastak
reels (part07, part08, part09) put `"intro": false` in the story file: narration starts at once, the hook text shows from
frame 1, and the brand knocks play softly under the first line. Make line 1 an extra strong hook. After those 3 have
been live 2+ days, compare their average watch time with reels 01-06 in the Monday note and recommend keep or revert.

## Story file format (stories/partNN.json)
{"id": "NN", "series": "...", "hook": "भाग N 😨\\N<series title>",
 "beds": [{"file": "night_forest_crickets", "scenes": "APRBK", "gain": -14}, ...],
 "lines": [{"scene": "A", "text": "...", "tts": "optional voice spelling", "pace": 0.93, "gap": 0.8,
            "sfx": ["knock", {"file": "payal_ghungroo", "src": 4.0, "offset": 0.5, "dur": 3.0, "gain": -16}]}],
 "caption": "..."}

Scenes available (toolkit/make_reel.py, SCENES dict): A village night, P forest road walk with lantern,
R running figure, B well at night with person + lantern, C eyes in well water (top view), M grey dawn crowd,
E old man by oil lamp in hut, K door with light underneath + shadows, D end card.
New stories will need new scenes (highway, haveli, train, hostel room...): add a `scene_X()` function in the same
silhouette style (dark sky gradient, black silhouettes, warm glow accents) and register it in SCENES.

Built-in sfx: footsteps, run, whoosh (also turns the lantern off in scene B), wail, heartbeat, sting, sting_soft, knock.
File sounds in sounds/: night_forest_crickets, water_drip_cave, payal_ghungroo, ghost_whispers, female_crying,
jump_scare (long rising build), horror_trailer (tension bed). Keep the narration clearly louder than the background.
