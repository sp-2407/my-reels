# Dastak-e-Darr daily reel — runbook

Owner: Shubham (Instagram @dastak_e_darr). He only approves; everything else is done here.
Language with him: simple English, short steps. Reels are in Hindi.

## Daily run (scheduled ~8:22 AM IST, reel must reach him by 9 AM)
1. Setup: `bash toolkit/setup.sh` (installs packages, Hindi font, voice model into .models/).
2. Read `STORY_GUIDE.md` and `stories/series_log.md`. Decide today's reel: next part of the current series,
   or a new series from the ideas list (or a better original idea). Never repeat a story already in the log.
3. Write `stories/partNN.json` (NN = next number after the highest existing file). Follow the guide:
   hook in line 1, specific details, escalation, cliffhanger or twist, follow call to action in the last line.
   Add new scene functions to toolkit/make_reel.py if the story needs a new setting.
   No-intro test (approved by Shubham 7 Dec 2026): parts 07-09 use `"intro": false` (see STORY_GUIDE.md).
4. Pronunciation: `python3 toolkit/audit.py stories/partNN.json` and fix every flagged word via the `tts` field.
5. Render: `python3 toolkit/make_reel.py stories/partNN.json` -> reels/reel_NN.mp4
   (defaults: voice hm_omega = final male narrator, speed 1.08, 2-3 word subtitle chunks).
6. Check: extract 6-8 frames with ffmpeg, look at them (subtitles readable, nothing hidden behind subtitles,
   Hindi renders correctly), and confirm duration 40-60 s.
7. Send the video with SendUserFile (status proactive) and a short message: one-line story summary, the caption,
   and "Reply approved to schedule it for 8:30 PM today, or tell me what to change." Also send a push notification.
8. Wait for his reply in this session. Apply changes and re-send if he asks.

## On "approved"
1. `git add reels/reel_NN.mp4 stories/partNN.json` + any toolkit changes; commit; push
   (`git -c push.negotiate=true push`). Commit as sp-2407 <sp-2407@users.noreply.github.com>.
2. Confirm https://raw.githubusercontent.com/sp-2407/my-reels/main/reels/reel_NN.mp4 returns HTTP 200
   and matches the local file size.
3. Buffer: organization "My organization", Instagram channel dastak_e_darr (id 6b1023008541f09ecb1cad51).
   create_post with mode customScheduled, dueAt today 20:30 +05:30 (if less than 15 min away, ask him for a time),
   schedulingType automatic, assets video url = the raw GitHub URL, thumbnailOffset 4000,
   metadata.instagram {type: reel, shouldShareToFeed: true, isAiGenerated: true}, text = caption.
   Never use shareNow. Never publish without his explicit approval of that exact video.
4. Update `stories/series_log.md` with a 2-3 line summary of the part and its schedule; commit and push.
5. Tell him it is scheduled (time, caption) in 2-3 lines.

## Weekly (Mondays)
Use Buffer get_aggregated_post_metrics / get_post with metrics to send a short performance note:
which reels did best and one concrete idea for the coming week.

# Second page: Rahasya Bharat Ke (mythology + Indian history)

Files: `bharat/STORY_GUIDE.md` (rules, accuracy, scenes), `bharat/series_log.md` (log + ideas),
stories in `bharat/stories/partNN.json`, reels in `bharat/reels/reel_NN.mp4`. Same toolkit: a story with
`"page": "bharat"` gets the Bharat logo, bell intro, santoor + harmonium drone music, voice hm_psi and the on-screen tag from `"tag"`.

## Daily run (separate scheduled task at 8:13 AM IST, reel must reach him by 9 AM)
1. `bash toolkit/setup.sh`.
2. Read `bharat/STORY_GUIDE.md` and `bharat/series_log.md`. Alternate types: if the last reel was पौराणिक कथा,
   make इतिहास today, and the other way round. Never repeat a story in the log.
3. Research before writing: web-search the scripture passage or the historical facts (names, dates, places)
   and stay faithful to them. Write `bharat/stories/partNN.json`.
4. Audit, render (`python3 toolkit/make_reel.py bharat/stories/partNN.json`), check 6-8 frames, duration 50-60 s.
5. Send with SendUserFile (status proactive): one-line summary, the source used, caption, and
   "Reply approved to schedule it for 7:00 PM today, or tell me what to change." Push notification too.

## On "approved"
Same as Dastak, with: git add `bharat/reels/reel_NN.mp4 bharat/stories/partNN.json`; raw URL
https://raw.githubusercontent.com/sp-2407/my-reels/main/bharat/reels/reel_NN.mp4 ; Buffer Instagram channel for
Rahasya Bharat Ke = rahasya_bharat_ke (id 6b118dcd8541f09ecb3181b0; never post Bharat reels to dastak_e_darr), dueAt today 19:00 +05:30,
same reel metadata (type reel, shouldShareToFeed true, isAiGenerated true). Update `bharat/series_log.md`.
Buffer free plan allows 10 scheduled posts in total across both pages, so never queue far ahead.

# Narration voice: Sarvam AI (both pages)
- `toolkit/voice_config.json` picks the voice per page: {"engine": "sarvam", "pages": {"dastak": {"model", "speaker", "pace"},
  "bharat": {...}}}. No file (or "engine": "kokoro") = the free Kokoro voice, as before.
- The Sarvam key is a network secret on the **Default** Claude Code cloud environment (header api-subscription-key for
  api.sarvam.ai). Never ask for the key, never put it in a file, the repo, a message or memory. It only works in sessions
  and scheduled tasks that run in that environment; chat sessions cannot reach Sarvam.
- make_reel.py prints a `VOICE:` line. If it says FALLBACK (no credit, network, Sarvam down), the reel was still made with
  Kokoro: tell Shubham in the approval message, quote the reason in plain words, and if it mentions credits ask him to
  top up at indus.sarvam.ai > Settings > Billing.
- Sarvam reads the normal `text`; use a line's `tts_sarvam` field only to fix a word Sarvam says wrongly (the `tts` field
  is for Kokoro only). Each reel uses about 650 characters (about Rs 1-2).
- Test a voice: `python3 toolkit/sarvam_tts.py "<text>" out.wav --model <model> --speaker <speaker> --pace 0.95`.
