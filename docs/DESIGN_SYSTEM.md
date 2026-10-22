# Design system — light-only academic UI

References: [Microsoft Fluent typography](https://fluent2.microsoft.design/typography), [Fluent layout](https://fluent2.microsoft.design/layout), [Fluent tokens](https://fluent2.microsoft.design/design-tokens), and Google Material accessibility/feedback principles.

- Fonts: UI `Segoe UI`, fallback Arial; display heading Georgia, fallback serif; numbers tabular.
- Type: page headline 34/42, section 23/32, subhead 17/26, body 14/23, labels 12/18; weights 400/600/700 only.
- Colour: white `#fff`, page `#f7f9fb`, ink `#152b41`, muted `#587086`, primary `#235b8c`, border `#dce4eb`, positive `#177d67`, caution `#aa7020`. Do not implement dark mode.
- Spacing: 4, 8, 12, 16, 24, 32, 40, 48 px. Content max 1280 px.
- Compositional rules: clear page hierarchy, precise aligned labels, generous whitespace, flat semantic sections, minimal 1px borders, no decorative gradients or oversized round cards.
- Inputs have labels, hint text and visible focus. Interactive controls have `[data-tip]` tooltips on hover and `:focus-visible`; charts use focusable markers and per-series legends.
- WCAG goals: 4.5:1 text contrast, focus styles, usable touch controls, semantic landmarks, reduced motion.
- Responsive: wide grid desktop, stacked cards and scrollable tables mobile, no horizontal viewport overflow.
