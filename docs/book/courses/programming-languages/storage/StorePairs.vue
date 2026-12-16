<template>
  <figure class="pairs">
    <figcaption>两次求值中的位置对应</figcaption>
    <div class="grid">
      <strong>左侧存储</strong><span>双射</span><strong>右侧存储</strong>
      <div class="step">内层分配完成 · π₁</div>
      <div class="cell">ℓ₀ <span>↦</span> 2</div>
      <div class="pair">↔</div>
      <div class="cell">ℓ₄₁ <span>↦</span> 2</div>
      <div class="step">外层分配完成 · π₂</div>
      <div class="cell">ℓ₀ <span>↦</span> 2</div>
      <div class="pair">↔</div>
      <div class="cell">ℓ₄₁ <span>↦</span> 2</div>
      <div class="cell outer">ℓ₁ <span>↦</span> ℓ₀</div>
      <div class="pair outer">↔</div>
      <div class="cell outer">ℓ₄₂ <span>↦</span> ℓ₄₁</div>
    </div>
    <div class="key">↦ 表示位置中存放的值，↔ 连接两边对应的位置。最后一行是新增的一对。</div>
  </figure>
</template>

<style scoped>
.pairs {
  margin: 1.6rem auto;
  max-width: 32rem;
  padding: clamp(10px, 3vw, 20px);
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  background: var(--vp-c-bg);
}
figcaption { color: var(--vp-c-text-1); font-size: 1rem; font-weight: 600; text-align: center; }
.grid {
  display: grid;
  grid-template-columns: 1fr clamp(36px, 10vw, 68px) 1fr;
  align-items: center;
  text-align: center;
  gap: 6px 0;
  margin: 12px 0;
  font-size: 14px;
}
.step {
  grid-column: 1 / -1;
  margin-top: 6px;
  padding-top: 6px;
  border-top: 1px solid var(--vp-c-divider);
  color: var(--vp-c-text-2);
}
.cell, .pair { font-size: clamp(16px, 4vw, 20px); line-height: 2.2; }
.cell { border-radius: 6px; background: var(--vp-c-bg-soft); white-space: nowrap; }
.cell span { margin: 0 .12em; }
.pair { color: var(--vp-c-text-2); }
.outer { color: var(--vp-c-brand-1); font-weight: 600; }
.cell.outer { background: var(--vp-c-brand-soft); }
.key { color: var(--vp-c-text-2); font-size: 14px; line-height: 1.65; }
</style>
