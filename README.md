# umbertofasci.net

My personal site and blog, built with [Quarto](https://quarto.org). Pushing to `main` publishes the site.

Preview it with `quarto preview`.

## Write a post

1. Copy `blog/2026-10-19-hello-world/` to `blog/YYYY-MM-DD-your-title/`.
2. Fill in the title, description, date and categories, and delete the `draft: true` line.
3. Replace `cover.png` with a 16:9 image (1600×900 works well).

The reading time, header, "On this page" list and share links are added for you.

## Bring back Projects

1. Copy `projects/example-project/` to a new folder, fill it in, and delete its `draft: true` line.
2. Delete the `draft: true` line in `projects/index.qmd`.
3. In `_quarto.yml`, remove the `#` in front of the two "Projects" lines.

## Add a character

Put an empty div where you want it, with a blank line above and below:

```markdown
::: {data-tj="flight"}
:::
```

| Name | What it does |
| --- | --- |
| `flight` | The bot flies across to its star. Click it to fly again. |
| `bot` | One bot that watches the cursor. Click it to spin. |
| `thinker` | The thinker on his bar chart. Click him and he has an idea. |
| `join` | Two bots push two circles together. |
| `swarm` | The live swarm from the home page. |

## Where things are

- `styles/light.scss`, `styles/dark.scss`: colors for each mode
- `styles/join.scss`: layout and type
- `assets/join.js`: animations (settings at the top)
- `author.qmd`: bio and work history
