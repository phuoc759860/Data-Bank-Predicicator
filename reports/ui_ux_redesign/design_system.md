# Bank Marketing Intelligence — UI/UX Design System

**Scope:** Streamlit application in `app/`
**Direction:** Calm, enterprise fintech analytics
**Source workflow:** `ui-ux-pro-max` (`Data-Dense Dashboard` style), adapted for an
analytics workspace rather than a marketing landing page
**Persisted generator output:** `design-system/bank-marketing-intelligence/MASTER.md`

---

## 1. Design Direction

The workspace is designed as a **decision-support tool**, not a promotional site.
The visual language is restrained, evidence-led, and operational:

- Dense information with a clear reading order rather than decorative cards.
- A dark navy navigation rail and light analytical canvas for strong orientation.
- Navy for structure, teal for evidence and positive outcomes, amber for thresholds
  and caution, and neutral slate for secondary information.
- Numbers use a monospaced face so KPIs, probabilities, and rates align visually.
- Borders and one-pixel rules carry most of the structure; shadows are subtle and
  used only to separate surfaces.
- Every page states provenance and interpretation limits near the content it qualifies.

The generated “App Store Style Landing” page pattern was deliberately not used.
It does not fit a five-page operational analytics application.

---

## 2. Color Tokens

| Token | Hex | Role |
|---|---|---|
| Navy 950 | `#08111F` | Sidebar, hero, dark surfaces |
| Navy 900 | `#0F172A` | Headings, primary text |
| Navy 800 | `#16233A` | Soft dark surface |
| Blue 900 | `#1E3A8A` | Primary button, active navigation edge |
| Blue 700 | `#1D4ED8` | Primary hover, links |
| Blue 600 | `#2563EB` | Keyboard focus ring |
| Teal 700 | `#0F766E` | Data accent, section eyebrow, active tab |
| Teal 500 | `#14B8A6` | Active-navigation rail, hero glow |
| Teal 100 | `#CCFBF1` | Accent chip background |
| Amber 700 | `#B45309` | Warning icon/foreground |
| Amber 600 | `#D97706` | Threshold and attention accent |
| Amber 500 | `#F59E0B` | Highlight accent |
| Amber 100 | `#FEF3C7` | Warning callout background |
| Green 700 | `#047857` | Verified/ready status |
| Red 700 | `#B91C1C` | Caution status |
| Violet 600 | `#6D28D9` | Fourth KPI/cluster accent only |
| Background | `#F6F8FB` | Application canvas |
| Surface | `#FFFFFF` | Cards, panels, forms |
| Line | `#DDE5EF` | Default border |
| Line strong | `#CBD5E1` | Inputs and emphasised borders |
| Text muted | `#475569` | Supporting copy |
| Text subtle | `#64748B` | Metadata on white surfaces |

Chart series: `#1E3A8A`, `#0F766E`, `#D97706`, `#6D28D9`, `#0369A1`, `#64748B`.
Subscription outcomes: No `#94A3B8`, Yes `#0F766E`.

---

## 3. Typography

| Role | Family | Usage |
|---|---|---|
| Interface / body | **IBM Plex Sans** | Headings, prose, labels, controls |
| Numeric / metadata | **IBM Plex Mono** | KPI values, chips, percentages, code |

The generator recommended Fira Sans/Fira Code. IBM Plex Sans/Mono was selected for
this bank analytics context because it has a more institutional tone, strong
tabular numerals, and excellent legibility at small dashboard sizes. The generated
type hierarchy and data-dashboard intent are preserved.

Scale:

- Page title: `clamp(1.65rem, 2.35vw, 2.45rem)`, weight 600, tight tracking.
- Hero title: `clamp(1.75rem, 3vw, 2.85rem)`, weight 600.
- Section title: `1rem`, weight 600.
- Body/subtitle: `0.94rem`, line-height 1.58.
- Labels and eyebrows: `0.64–0.68rem`, uppercase, letter-spaced.
- KPI value: `clamp(1.42rem, 2vw, 1.82rem)`, IBM Plex Mono, weight 600.
- Chart text: 10–12px, IBM Plex Sans.

---

## 4. Spacing, Shape, Elevation

- Spacing follows a 4/8/12/16/24/32 rhythm with larger page-level gaps.
- Radius: `8px` controls, `12px` content cards, `16–18px` chart panels/hero.
- Shadows: `0 1px 2px rgba(15,23,42,.04)` for cards; `0 8px 24px rgba(15,23,42,.06)`
  only for hover/focus separation.
- Borders are preferred over shadow to keep dense layouts calm.
- Transitions: 180ms ease; all motion is disabled by `prefers-reduced-motion`.

---

## 5. Components

### Sidebar and navigation
- Navy background, logo lockup, six native Streamlit page links.
- Active item: translucent teal fill, white text, 3px teal inset rail.
- Keyboard focus uses a 2px teal outline so it remains visible on navy.
- Filter section label, explanatory caption, and an “in view” summary card.
- `initial_sidebar_state="auto"` keeps the workspace usable on tablets and phones.

### Page header
- Optional eyebrow, page title, one-sentence purpose statement, and up to three
  compact metadata chips.
- Home uses a dark hero variant with a restrained teal/navy radial glow.
- Metadata is monospaced to read as system provenance, not marketing copy.

### KPI cards
- Four-column responsive grid (2 at ≤1100px, 1 at ≤640px).
- Left accent bar, small outlined icon, uppercase label, monospaced value, muted note.
- Hover raises the border and shadow slightly without moving content.

### Status cards
- Used on Home to prove artifacts loaded: dataset, model, segmentation.
- Explicit `READY` pill with a dot; no invented status or metrics.

### Segment cards
- Used on Customer Segmentation.
- Colour keyed to cluster, cluster size, observed rate, and six actual profile facts.
- Stack to one column at ≤900px.

### Insight and caveat callouts
- Compact icon + title + text.
- Info (teal), warning (amber), caution (red) tones.
- Used for interpretation, causal caveats, and workflow guidance.

### Chart panels
- Streamlit bordered containers with the shared section heading.
- Charts have no redundant in-chart title when the panel already supplies one.
- Legends are horizontal at the top; gridlines are light and horizontal only.
- Rate bars label percentages only; sample size and subscriber count remain in hover
  tooltips, which prevents label clipping at 375px.

### Forms
- Field labels are always visible; no placeholder-only labels.
- White inputs, 1px slate border, blue focus ring.
- Form sections are numbered (`01`, `02`, `03`) with plain-language scope copy.
- Prediction results use native metrics plus a success/warning cue and interpretation note.

### Tables
- Streamlit dataframes with hidden index, % formatting, and progress columns where relevant.
- Wide tables scroll inside the dataframe, not at page level.
- The batch preview preserves the uploaded columns and appends model outputs.

### Buttons and tabs
- Primary: navy-blue fill, white text, 2.5rem minimum height.
- Download: white surface, blue border, fills blue on hover.
- Tabs: muted labels, teal selection indicator, navy active text.

---

## 6. Chart Language

- Same palette and typography across pages.
- Horizontal bars for categorical comparisons; values increase upward.
- Overall-rate reference line is a dotted slate line with a short annotation.
- Threshold lines use dashed amber.
- Donuts are used only for two-outcome or four-segment composition.
- PCA scatter is explained as a two-dimensional display, not as the clustering space.
- Axis labels and tick text use muted slate; grid is `#E7EDF5`.

---

## 7. Accessibility

Verified contrast pairs (WCAG 2.x, normal text target 4.5:1):

| Pair | Ratio |
|---|---|
| `#0F172A` on `#F6F8FB` | 16.78 |
| `#475569` on `#FFFFFF` | 7.58 |
| `#475569` on `#F6F8FB` | 7.12 |
| `#64748B` on `#FFFFFF` | 4.76 |
| `#B8C7D8` on `#08111F` | 10.99 |
| `#FFFFFF` on `#1E3A8A` | 10.36 |
| `#0F766E` on `#FFFFFF` | 5.47 |
| `#047857` on `#ECFDF5` | 5.21 |
| `#B45309` on `#FEF3C7` | 4.51 |

- Keyboard focus is a visible 2px outline: teal on the sidebar, blue elsewhere.
- Icons are decorative and `aria-hidden`; all icon-only controls retain accessible names.
- Page structure uses `header`, `section`, `aside`, and `footer` elements.
- Inputs keep programmatic labels; the prediction form exposes 15 labelled fields.
- `prefers-reduced-motion` disables transitions and animations.
- Charts have descriptive panel headings; legends and hover text are retained.

---

## 8. Responsive Rules

| Width | Behaviour |
|---|---|
| 1440px | Sidebar open, four KPI columns, two chart columns, 1140px content |
| 1024px | Sidebar open, two KPI columns, stacked charts where space is tight |
| 768px | Sidebar collapsed to its rail, full-width content, one chart per row |
| 375px | Off-canvas sidebar, single-column KPIs and cards, full-width charts |

At ≤900px, Streamlit horizontal blocks stack to a single column. At ≤640px, KPI,
status, workflow, and segment grids become single-column. Native dataframes remain
internally scrollable. No page-level horizontal overflow was measured at any of the
four target widths.

---

## 9. Deliberate Deviations from the Generated File

| Generated recommendation | Implemented decision | Reason |
|---|---|---|
| Primary `#1E40AF`, secondary `#3B82F6` | Navy `#1E3A8A`, teal `#0F766E` | More institutional and less saturated for dense financial data |
| Fira Sans / Fira Code | IBM Plex Sans / IBM Plex Mono | Stronger banking tone and tabular numerics |
| App Store landing pattern | Operational page headers and workflow cards | This is an analytics tool, not a landing page |
| Elevated card hover transforms | Border/shadow change only | Avoid layout shift in dense grids |

The generated master file remains as provenance and now links to this document.
