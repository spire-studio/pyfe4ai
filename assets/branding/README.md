# PyFE4AI brand assets

The mark is a rounded window with an opening at the top right. Inside, a few
data points lie on one side of an S-shaped curve; the curve is the function f,
drawn like a decision boundary. One amber point sits in the opening: f(x), the
only thing that leaves. The data never does.

There are two forms of the same mark:

| Form | Files | Use at |
| --- | --- | --- |
| Main mark (three points) | `mark.svg`, `mark-dark.svg` | 16–64 px, lockups, favicons, docs sidebar |
| Large mark (point grid) | `mark-large.svg`, `mark-large-dark.svg` | 96 px and up: covers, slides |

Below 96 px, use the main mark: the grid of the large mark does not survive
small sizes.

## Files

- `lockup.svg`, `lockup-dark.svg`: mark, wordmark and the line "Functional
  encryption for trustworthy AI". `lockup.png` is the light version as PNG, for
  places that cannot show SVG (the README image on PyPI).
- `lockup-zh.svg`, `lockup-zh-dark.svg`: the same with the Chinese line
  "隐算 · 开源密态计算库".
  In these four, the window of the mark runs from the top of the capitals to
  the foot of the second line, and the second line is as wide as the wordmark.
- `lockup-plain.svg`, `lockup-plain-dark.svg`: mark and wordmark only.
- `favicon.svg`: the main mark drawn heavier for 16–32 px; it switches to the
  dark colours under `prefers-color-scheme: dark`. `favicon.ico` holds 16, 32
  and 48 px; `icon-16.png`, `icon-32.png`, `icon-48.png` are the same sizes as
  PNG.
- `apple-touch-icon.png` (180 px, white rounded tile), `icon-192.png` and
  `icon-512.png` (white square, for avatars).
- `social-card.svg`, `social-card.png`: 1200 × 630 Open Graph image of the
  project page. `social-card-github.png`: 1280 × 640, for the GitHub social
  preview (set by hand under Settings → General). The headline and the picture
  say the same thing: "encrypted data" stands on the dark ciphertext, "Reveal
  only" on the amber of f(x); the three parts of the key ask the three
  questions of the project page.
- `mark.pdf`, `mark-large.pdf`, `lockup.pdf`: vector copies for LaTeX.

The `-dark` files are for dark backgrounds. All text is converted to outlines,
so no font is needed to show the files.

## Colours

| Role | Light background | Dark background |
| --- | --- | --- |
| Window, "FE" | `#2F6BC2` | `#6AA8F5` |
| Output point f(x) | `#E8900C` | `#F7AE33` |
| Curve, "Py" and "4AI" | `#111D33` | `#EEF3FA` |
| Data points, second line | `#586377` | `#A9B6CA` |

The amber is for the output point and other graphics, not for small text on a
white background (contrast 2.5:1).

## Fonts

The wordmark is drawn, not set in a font. The English line of the lockup uses
Source Sans 3 and the Chinese line Noto Sans SC. The social card uses the two
fonts of the project page (`site/assets/fonts/OFL.txt`). All are under the SIL
Open Font License 1.1.
