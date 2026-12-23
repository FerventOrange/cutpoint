# Known limits

Things Cutpoint does not handle yet, or handles only in part. Most are rare or have been seen
only in generated test media. Each line names the issue it came from, and is removed when the
limit is fixed.

## Gameplay and kill feed

- A popup line "<kill word> by <name>" is kept apart from your own kills only when the word is the English "by"; in another language such a line can count as your own kill. (#1582)
- A solid kill icon that fills most of the space between two names can go unseen, and that feed row then gives no kill. Seen only in generated test images. (#1608)
- During HUD discovery, a small text log just under a much larger banner can be merged into the banner's region. Seen only in generated test images. (#1609)
- When one kill-feed row is read as a kill, then for a few seconds as a notice, then as a kill again, it can count as two kills. Seen only in generated tests. (#1675)
- When a kill's feed row was read as two separate notices before the kill itself was read, the earlier notice can stay as an extra event next to the kill. Seen only in generated tests. (#1680)
- Two kill-feed rows that overlap on screen can be read as one line when the text is very small, as on a low-resolution or letterboxed video; their kills can then be merged or missed. Seen only in generated tests. (#1681)
- A kill feed whose rows fade out within seconds, in the same screen region as stream chat, can be dropped together with the chat, so its kills are lost. No real footage like this has been found. (#1700)
- Kill feeds that write the kill as a word such as "shot down" or "crashed" are untested on real footage, so their kill lines may be read with the wrong words. No such footage has been found. (#1225)

## Talk

- The transcript goes to the dialogue reader as plain lines, so speech that sounds like an instruction to the model can change which talk stretches are marked funny or heated. Nothing else in the analysis is affected. (#1142)

## Vision

- Hosted Vision models are sent no fixed seed, so their ratings of the same moments can differ between runs. Ollama ratings repeat with the same model setup; use Ollama when you need repeatable ratings. (#1866)

## Rerank

- After the cache is pruned, `cutpoint rerank` can rank without the visual moments and not say so. Run `cutpoint rerank <project> --style NAME --analyze` to analyze again and get them back. (#1918)

## Sound and timing

- When a recording holds two copies of the same audio track that were encoded separately, both can be kept in the mix, so that sound plays louder. (#1865)

## Clips and project folders

None listed.

## 360

None listed.

## Install and CI

None listed.

## Development

- The HUD row groupers in discovery and in the kill-feed reader differ on purpose; they are merged only once a bench run shows no lost events. (#1266)
- The tests that check when a saved 360 camera path is reused repeat for each entry point, until the reuse keys become one function. (#1279)
- `MENU` is bound in both `events/menu_rules.py` and `events/ocr_read.py`, so a test that changes it must patch both; the check that `import cutpoint.cli` loads no heavy module is marked `slow` and runs only in the full suite. (#1282)
