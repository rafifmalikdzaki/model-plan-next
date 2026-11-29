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

## Reference component decisions

The Floorplan viewer and its nine UI modules informed this review. Model Plan follows the sequence from orientation to selection to evidence. A graph card represents an operation, its ports represent tensor inputs, and a backward trace belongs to one selected loss.

| Reference component family | Model Plan decision |
| --- | --- |
| Project header, board context, breadcrumbs, Up and history | The model explorer establishes scope. The breadcrumb returns to the parent graph and restores its camera. Back and Forward navigate view history. |
| Stage, columns, nested cards, connectors, ports and hover details | Use the infinite canvas for the architecture atlas. Group operations by model stage. Show input identity at a merge and highlight neighboring routes on hover or keyboard focus. Use the inspector for long descriptions. |
| Camera, semantic zoom, selection and focus | Drag to pan, pinch at a point to zoom, or use Fit to recover. Low-zoom labels and an operation key keep small nodes selectable. A brief pulse shows route direction; reduced-motion users retain arrows and selection outlines. |
| Detail panel, resize handle, hide action and mobile sheet | The atlas inspector can be resized on desktop and stacks below the map on small screens. The recorded capture adds a collapsible inspector and a choice of anchored or docked plots. |
| Global search, results palette, node/edge/background menus | Use Find in atlas or the slash key to locate a model, block, or operation and center it on the canvas. Selection actions offer centering, copying its link, and distributions for applicable branches. The native file explorer filters operations and tensors. |
| Relationship filter, legend, guided flows and playback | Keep branch labels and wiring visible while switching Forward or Backward. Selecting a saved loss identifies disconnected routes. Follow a route steps through actual incoming or outgoing branches, retains the selected loss, and exposes per-edge RMS or disconnection. |
| Glossary and technical-detail toggle | Put tensor dimensions, units, gradient definitions and sample provenance beside their evidence. Use disclosure for operation settings and parameter details. |
| Health findings, dismissals, recent work and change overlays | Show measured zeros, missing records and disconnected paths separately. Reserve model-health verdicts and change badges for investigations with comparable runs and linked evidence. |
| Screens lens and planning blueprint | Offer model overview, block detail and tensor distributions as entry points. Identify teaching diagrams, imported file metadata and recorded passes explicitly. |
| Start-here tour and guided highlights | Put the walkthrough on the public introduction. Local launches open the workspace directly. A reader can revisit the recorded example without running a model. |
| Contextual Ask, reference chips, engine choice, progress and answers | Use stable evidence addresses and MCP reads for agent context. A future in-workspace investigation would need explicit execution controls, compute accounting and approval handling. |
| Export options, dialogs, toasts, loading and empty states | Share a view address or export an offline HTML report. Show copy confirmation, file-read status, unavailable evidence and recovery actions at the relevant control. |
| Theme switch, shortcut hints and cloud promotion | Preserve system/light/dark choices and discoverable keyboard controls. The local inspection workflow requires no account or hosted upload. |
