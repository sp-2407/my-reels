# Rahasya Bharat Ke — storytelling guide

Page: Instagram "Rahasya Bharat Ke" (@rahasya_bharat_ke). Audience: Indian viewers, Hindi.
Niche: untold stories of Bharat. Two content types, alternating day by day:
- **पौराणिक कथा** (mythology): lesser-known stories from the Mahabharata, Ramayana, Puranas, Upanishads and regional folklore.
- **इतिहास** (history): mysteries of India — forts, kings, lost treasures, unsolved mysteries, forgotten heroes.
Every reel shows its tag on screen via the story file's `"tag"` field: `"पौराणिक कथा"` or `"इतिहास"`.

## Accuracy and respect (most important)
- Mythology: stay faithful to the source text. Name the source in the first line or caption
  (e.g. "महाभारत के आदि पर्व में...", "शिव पुराण के अनुसार...", "कथाओं के अनुसार..." for folklore with many versions).
  Do not invent events, dialogue that changes meaning, or "secret" facts. Where versions differ, follow the best-known
  text and say "एक कथा के अनुसार". Speak of deities, rishis and scriptures respectfully; never mock any faith or community.
- History: only established facts. Separate fact from legend clearly ("इतिहासकार मानते हैं..." vs
  "स्थानीय लोककथा कहती है..."). Dates, names and places must be checked by web search before writing.
  No conspiracy claims, no political or communal angles, no blaming real communities.
- Mystery is in the *telling* (hook, pacing, cliffhanger), never in distorting facts.
- Visuals: silhouettes only. Deities and rishis are shown as silhouettes or light, never as caricatures.

## Format
- 50–60 seconds total, 9–11 lines, simple spoken Hindi (avoid heavy Sanskrit; explain any term in a few words).
- Line 1 = hook in the first 3 seconds: a surprising fact or question ("महाभारत में एक ऐसे ऋषि की कथा है, जिन्होंने...").
- One concrete detail per scene (a name, a number, a place, an object).
- Escalate, then end on a cliffhanger or a "wow" fact, and a follow call to action in the last line.
- Multi-part stories are fine (2–3 parts) when the story is long; standalone stories are fine too.
- Mythology series continue on the next mythology day (every second day).

## Visual scenes (toolkit/make_reel.py, SCENES)
T old palm-leaf manuscript with diya (intro / outro frame), J rishi ashram at golden dusk, G forest path with a
woman walking and a snake, F a rishi kneeling alone in a moonlit forest, V a radiant figure of light before a
kneeling rishi, L dawn with a figure lying on leaves and a rishi beside, D end card.
History stories will need new scenes (fort on a hill, palace hall, treasure vault, temple ruins, battlefield at dusk,
stepwell...). Add `scene_X()` functions in the same warm silhouette style with a single unused letter key
and register them in SCENES.
Sounds: page intro is a temple bell; background music is a synthesized santoor melody (raga Bhairav) over a soft harmonium drone (toolkit/bharat_music.py, default "santoor+drone"; a story can set "music" to tanpura, flute, santoor, drone or a mix like "flute+drone"). Line sfx: "bell" (at line start),
"bell_end" (after line), "sting", "sting_soft", "heartbeat", "footsteps", "run", "whoosh", "fire" (yagna/fire crackle
under the whole line), "hiss" (snake hiss mid-line). Avoid horror beds (ghost_whispers, female_crying) on this page.
Sound rules (Shubham, 8 Dec 2026): use "sting"/"sting_soft" ONLY on a line that mentions a snake bite (डसना); no stings
anywhere else. Use "fire" where a yagna, fire or burning is on screen, and "hiss" where a snake appears or acts.
Real recorded sounds he attaches go in sounds/ and are used with {"file": name} sfx.

## Story file format (bharat/stories/partNN.json)
{"id": "NN", "page": "bharat", "tag": "पौराणिक कथा" | "इतिहास", "series": "...", "hook": "<title>\\N<subtitle>",
 "lines": [{"scene": "J", "text": "...", "tts": "optional voice spelling", "pace": 0.95, "gap": 0.7, "sfx": ["bell"]}],
 "caption": "...", "beds": []}
Render: `python3 toolkit/make_reel.py bharat/stories/partNN.json` -> bharat/reels/reel_NN.mp4 (voice hm_psi).
Pronunciation: `python3 toolkit/audit.py bharat/stories/partNN.json`. The flag on जिन्होंने is a false alarm.

## Caption
Title + tag emoji line, one-line teaser with the source named, follow CTA, then 8–10 hashtags
(#mahabharat #ramayan #pauranikkatha #indianmythology #indianhistory #itihas #untoldstories #rahasyabharatke #hindistory #reelsindia),
choosing the ones that fit.
