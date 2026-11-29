---
name: Model Plan
description: Browser-Core Modernism for offline model and tensor inspection.
colors:
  accent: "#06b6d4"
  action: "#00576a"
  bg: "#f3f4f6"
  panel: "#ffffff"
  tabstrip: "#e9ecf0"
  canvas: "#fafbfc"
  text: "#182230"
  muted: "#526071"
  border: "#e5e7eb"
  strong-border: "#d1d5db"
  glow: "#e0f7fb"
  link: "#096579"
  dark-bg: "#17191c"
  dark-panel: "#222428"
  dark-tabstrip: "#1b1d20"
  dark-canvas: "#191b1e"
  dark-text: "#edf1f5"
  dark-muted: "#b1bac6"
  dark-border: "#383c42"
  dark-strong-border: "#555e6a"
  dark-glow: "#163b45"
  dark-link: "#79d7e7"
typography:
  display: {fontFamily: "Inter, sans-serif", fontSize: "clamp(42px, 5.25vw, 72px)", fontWeight: 600, lineHeight: 0.9, letterSpacing: "-0.04em"}
  workspace-title: {fontFamily: "Inter, system-ui, sans-serif", fontSize: "26px", fontWeight: 720, lineHeight: 1.13, letterSpacing: "-0.035em"}
  body: {fontFamily: "Inter, sans-serif", fontSize: "16px", lineHeight: 1.6}
  control: {fontFamily: "Inter, system-ui, sans-serif", fontSize: "12px", fontWeight: 620}
  readout: {fontFamily: "JetBrains Mono, ui-monospace, monospace", fontSize: "12px"}
rounded: {control: "4px", row: "5px", address: "6px"}
spacing: {compact: "4px", inline: "8px", section: "16px", group: "24px"}
components:
  launch: {backgroundColor: "{colors.action}", textColor: "{colors.panel}", rounded: "{rounded.control}"}
  explorer-row: {backgroundColor: "{colors.glow}", textColor: "{colors.link}", rounded: "{rounded.row}", padding: "4px 7px"}
  address: {backgroundColor: "{colors.bg}", textColor: "{colors.text}", rounded: "{rounded.address}", height: "33px", typography: "{typography.readout}"}
  shape-readout: {backgroundColor: "{colors.glow}", textColor: "{colors.link}", rounded: "{rounded.control}", padding: "3px 6px"}
  plot-choice: {backgroundColor: "{colors.glow}", textColor: "{colors.text}", rounded: "{rounded.control}", padding: "8px 12px"}
---

# Design System: Model Plan

## Overview

**Creative North Star: "Browser-Core Modernism"**

Model Plan reads like a browser with its inspection tools open. The tabs and address locate the current view. The explorer names the model, the canvas shows its connections, and Properties identifies the selected tensor.

The release preview gives a new reader a layer to select before opening the full workspace. Inside the workspace, compact controls leave room to follow an edge or compare two distributions.

**Key Characteristics:**

- A shared browser frame for navigation and theme controls.
- A visible selection that connects the drawing to its properties.
- Readable dimensions, sample counts and evidence references beside the data they describe.

## Colors

**Primary.** Cyan outlines the active tensor and keyboard focus. Selected rows pair the pale cyan surface with darker teal text. In dark mode the same roles use a deep teal surface and light cyan text. The landing's primary action uses white text on deep teal.

**Secondary.** The graph distinguishes named branches with green, blue, brown and violet wires. The distribution plots distinguish two samples with teal and violet marks and different line styles. Branch identity survives selection and a change of theme.

**Neutral.** The tab strip and page background frame light panels and a near-white canvas. The dark theme keeps these surfaces distinct through charcoal tones, lighter rules and pale text. The theme control applies across views and stores the choice locally.

**The selection rule.** Outline the selected port in cyan and keep the branch color visible in its center.

## Typography

Inter carries headings, commands and explanations. The landing display uses tight spacing and a short line height. Workspace titles use a smaller, heavier setting. The inspector title steps down to 18px, and its pane heading uses 13px bold. The plot title scales from 28px to 44px.

**The readout rule.** Use JetBrains Mono for addresses, tensor dimensions, plot context and evidence identifiers. Keep explanatory sentences in Inter. Both fonts travel with the offline preview.

## Layout

The browser frame has a tab strip above the address row. At full desktop width, the explorer occupies 256px on the left, Properties starts at 320px on the right, and the graph takes the space between them. A draggable separator changes the inspector width. The canvas has a 20px square grid and an adjacent legend.

At 1200px and below, the explorer narrows to 205px. At 960px it narrows to 175px and Properties moves below the graph. At 640px the explorer becomes a two-column model chooser above the workspace. The landing's two-column introduction stacks at 800px. Checkpoint comparisons stack at 740px.

## Elevation & Depth

One-pixel rules separate the panes, toolbar and status areas. The landing's dark properties tooltip casts a short shadow over the grid. The full-window plot viewer has a subtle frame shadow. Inside it, ruled bands group controls, data and source details.

## Shapes

Tabs have rounded upper corners. Controls, readouts and address fields use small radii. Graph nodes are rectangles with rounded corners, directional edges and circular ports. A thicker stroke identifies a selected path. Backward flow adds dashed arrows over faint forward wiring.

## Components

- **Browser navigation.** Overview and Workspace use raised tab silhouettes. The current tab shares the address row's surface. The editable address can reopen a model, plot or checkpoint.
- **Release preview.** Pair the launch and plot actions with an interactive layer diagram. Selecting a node moves the pointer and updates its adjacent property readout. Reduced-motion preferences suppress the pointer transition and release pulse.
- **Inspector.** Align the selected tensor name, port choices, dimensions and gradient availability above appearance controls. A recorded zero remains a measured value. Missing data gets an explanation. Edit the label size through a scrub-capable numeric field. Pair the selection color's 16px swatch with its hexadecimal readout.
- **Tensor plots.** Keep the metric, plot type, branch names, sample counts and source together in the offline viewer. Histogram bars cover shared numeric bin spans across both samples, with a bin boundary at zero when the range crosses zero. The ECDF shows the fraction at or below a value. The box plot summarizes each sample on a common axis. Expandable tables expose the plotted values or summaries.
- **Checkpoint comparison.** Keep the chosen training step above the paired branch traces and intervention results. Preserve the step in the evidence reference so another reader can reopen the comparison.

## Do's and Don'ts

- **Do** retain the selected tensor's identity when following an edge or reversing flow.
- **Do** place branch labels, units and counts beside the comparison.
- **Don't** render missing measurements as zero.
- **Don't** present teaching fixtures as observed model behavior.
