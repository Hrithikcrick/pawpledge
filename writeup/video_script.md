# Demo video script (target 2:45, hard limit 3:00)

Record the live site in a desktop browser at 1280x800, plus one phone-sized clip. Plain screen capture with
voice-over is enough; the rubric gives no points for editing. Upload to YouTube as Unlisted or Public.

| Time | Screen | Voice-over |
|---|---|---|
| 0:00-0:15 | Feed (home) | "Rescues pay for every day an animal waits. PawPledge turns that into small, itemised goals, and shows donors the pets most likely to wait longest." |
| 0:15-0:35 | Scroll the feed, hover a card's "Shown because" line, click "Likely long stay" | "The order comes from a forecaster trained on fifteen thousand PetFinder.my listings. Each card says why it's shown. Long-stay pets get priority, and a fairness boost lifts pets whose photos draw fewer views." |
| 0:35-1:05 | Open a high-risk pet. Show the forecast bars, then the basket | "This dog has about an 80% chance of waiting more than a month, so the goal funds that many days of food, plus the vaccination and sterilisation the profile says are missing. The model is calibrated: when it says 60%, about 60% of past pets really waited that long." |
| 1:05-1:30 | Pick "One week of care", Give, show the sponsor match line, Confirm, then the receipt | "A one-week gift. A sponsor pool doubles it automatically because this pet meets the sponsor's long-stay rule. Payments are sandboxed here; in production they go straight to the shelter's own gateway, so we never hold money." |
| 1:30-2:05 | For shelters: "Try sample photos". Wait for scores; point at "Best cover" and the live forecast | "Shelters add photos. A SigLIP 2 model distilled into a small PE-Core network runs right here in the browser: no upload, no server cost. It picks the strongest cover photo, and its features also sharpen the wait forecast. We only show the blur tip, because blur is the one photo rule our data supports." |
| 2:05-2:20 | Change Health to "Minor injury" and watch the goal update; click Publish | "Edit the profile and the goal updates instantly. Publish, and the campaign joins the feed." |
| 2:20-2:40 | Impact & costs: cost calculator, then the safeguards list | "Per thousand users, hosting is a few ringgit against roughly six hundred raised, because all the ML runs on users' devices. Bot traps, velocity limits and card-testing rules guard checkout." |
| 2:40-2:55 | How it works: the three model cards | "Every number here comes from our public Kaggle notebook, with rescuer-grouped validation and honest baselines. PawPledge: fundraising that costs almost nothing to run." |

Before recording: open the site once so the photo model is cached, and use "Reset demo data" on the
Impact page so totals start clean.
