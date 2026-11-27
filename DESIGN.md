---
name: SteamML
description: Reference-based Steam game discovery interface
colors:
  primary: "#b5ecd1"
  primary-ink: "#102721"
  page: "#102321"
  intro: "#193633"
  surface: "#1d3935"
  deep: "#132b28"
  divider: "#41605b"
  text: "#f1f8f3"
  secondary-text: "#bdd2c9"
typography:
  display:
    fontFamily: "Segoe UI, system-ui, sans-serif"
    fontSize: "4.15rem"
    fontWeight: 720
    lineHeight: 0.99
    letterSpacing: "-0.04em"
  section:
    fontSize: "1.85rem"
    lineHeight: 1.2
  label:
    fontSize: "0.86rem"
    fontWeight: 650
rounded:
  control: "5px"
  container: "8px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.primary-ink}"
    rounded: "{rounded.control}"
    padding: "9px 15px"
---

# Design System - SteamML

## Overview

The interface keeps the selected title as the visual anchor for each recommendation round. Steam cover art identifies the games. Shared genres, tags, and review counts explain the results right where the user decides what to open.

## Colors

Dark teals distinguish the hero header, page background, and cards. Mineral green highlights the search action, links, and metrics. Secondary text uses a light sage green to preserve contrast over dark backgrounds.

## Typography

Segoe UI organizes headings, controls, and metadata within a single type family. The hero display uses a larger scale to anchor the start of the flow. Section headings and affinity indicators carry distinct typographic roles. Metrics use tabular numerals. The hero title scales from 4.15 rem down to 3.4 rem at 920 px and 3 rem at 680 px. At 680 px, section headings scale from 1.85 rem down to 1.58 rem.

## Layout

Maximum container width is 1,180 px. Search and the reference game split the hero into two columns on desktop and stack vertically on mobile. The cover grid shifts from four columns to three, two, and one depending on available width.

## Elevation & Depth

Panels rely on tonal shifts and thin borders. The search dropdown uses a subtle shadow to separate from underlying content.

## Shapes

Horizontal cover images keep a 460:215 aspect ratio. Cards and search inputs use 8 px border radius. Buttons use 5 px border radius.

## Components

- The search button uses a mineral green background and lightens on hover.
- The search dropdown keeps focus on the input field and highlights the active option by color.
- The Genre section surfaces the matched genres near the start of the list.
- Each card combines cover art, actionable title, shared attributes, and a direct Steam link.
- Switching the reference game uses a 200 ms opacity transition and respects reduced-motion preferences.
