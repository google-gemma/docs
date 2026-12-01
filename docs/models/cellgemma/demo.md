---
title: CellGemma interactive demo
description: Explore single-cell drug and CRISPR knockdown predictions interactively with CellGemma in your browser.
models: [cellgemma]
hide:
  - toc
---

# CellGemma interactive demo

Explore how [CellGemma](model-card.md) predicts single-cell transcriptional responses directly in your browser. Pick a small-molecule drug (such as Panobinostat, Dasatinib, or Trametinib) on an A549 lung cell or a CRISPR gene knockdown (such as `MYC` or `DNMT1`) on a K562 cell to inspect the predicted radial expression shifts and top upregulated and downregulated genes.

<div class="demo-embed demo-embed--wide">
  <button
    type="button"
    class="demo-fullscreen-btn"
    aria-label="Toggle full screen"
    title="Toggle full screen"
    onclick="const embed = this.closest('.demo-embed'); if (!document.fullscreenElement) { embed.requestFullscreen(); } else { document.exitFullscreen(); }"
  >
    <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" fill="currentColor">
      <path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z"/>
    </svg>
    <span>Full screen</span>
  </button>
  <iframe
    src="https://google-cellgemma.hf.space"
    title="CellGemma Perturbation Studio interactive demo"
    loading="lazy"
    allow="clipboard-read; clipboard-write; fullscreen"
    allowfullscreen
  ></iframe>
</div>

If the embedded demo does not load, [open it directly on Hugging Face](https://huggingface.co/spaces/google/cellgemma). Want to run the same two-stage pipeline in Python? Follow the [perturbation prediction guide](inference.md).
