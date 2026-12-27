# Billboard ads

Both games read `ads-config.json` from the same folder. Edit it and upload it; no code changes are needed.
Oshodi Showdown (`shooter.html`) picks up changes the next time the page loads. The brands in the file now are made up.

## One ad

| Field | What it does |
|---|---|
| `id` | Short unique name, used in reports |
| `brand`, `tagline`, `cta` | Text on the board (24, 60 and 40 characters at most) |
| `colors`, `textColor`, `icon` | Two background colours, text colour and an emoji |
| `image` | Optional `https://` picture that replaces the drawn design. Use 1024 x 512 for Oshodi Showdown. Its host must allow cross-origin use (CORS), otherwise the drawn design is shown |
| `url` | Optional `https://` link. Adds a QR code to the board and an "Open offer" button in the menu |
| `promoCode`, `offerExpires` | Code the player unlocks by looking at the ad |
| `startDate`, `endDate` | Optional dates such as `"2027-01-31"` |
| `placements` | Which boards may show it. Leave it out for all of them |
| `exclusive` | `true` gives the ad sole use of the boards named in `placements` |

Boards in Oshodi Showdown: `bridge` (4 screens over the road), `gate` (2, one behind each base), `street` (4 in the back streets).

## Whole file

- `rotateSeconds`: how long each ad stays up. It is always at least 3 seconds longer than `viewSeconds`.
- `viewSeconds`: time an ad must be in view to count as a verified view and unlock its code.
- `allowPlayerToggle`: set to `false` to hide the players' Billboards on/off switch.
- `trackingEndpoint`: optional `https://` address that receives views as JSON. When it is empty, nothing leaves the player's browser.

Press F8 in the chase game to see the views counted in that browser, for both games.
