<template>
  <figure class="branch-choices" aria-label="同样两条轨迹，选择发生的时刻不同">
    <div>
      <strong>E · 输出 0 时已经选定</strong>
      <svg viewBox="0 0 268 142" role="img" aria-label="e 输出 0 到 u 或 v。u 只能输出 1，v 只能输出 2。">
        <g class="edges">
          <path d="M42 63 L110 30 m-10 -1 l10 1 -5 9 M42 79 L110 112 m-10 1 l10 -1 -5 -9"/>
          <path d="M148 26 H220 m-8 -6 l8 6 -8 6 M148 116 H220 m-8 -6 l8 6 -8 6"/>
        </g>
        <g class="labels">
          <text x="68" y="32">0</text><text x="68" y="122">0</text>
          <text x="184" y="13">1</text><text x="184" y="103">2</text>
        </g>
        <circle cx="24" cy="71" r="17" class="choice"/><text x="24" y="71">e</text>
        <circle cx="129" cy="26" r="17"/><text x="129" y="26">u</text>
        <circle cx="129" cy="116" r="17"/><text x="129" y="116">v</text>
        <text x="238" y="26">✓</text><text x="238" y="116">✓</text>
      </svg>
      <span>到达 u 或 v 后，只剩一条出边。</span>
    </div>
    <div>
      <strong>L · 输出 0 后才做选择</strong>
      <svg viewBox="0 0 268 142" role="img" aria-label="l 输出 0 到 w。w 还可以输出 1 或 2。">
        <g class="edges">
          <path d="M43 71 H109 m-8 -6 l8 6 -8 6"/>
          <path d="M147 63 L220 27 m-10 -1 l10 1 -5 9 M147 79 L220 115 m-10 1 l10 -1 -5 -9"/>
        </g>
        <g class="labels">
          <text x="76" y="57">0</text>
          <text x="174" y="31">1</text><text x="174" y="122">2</text>
        </g>
        <circle cx="24" cy="71" r="17"/><text x="24" y="71">l</text>
        <circle cx="129" cy="71" r="17" class="choice"/><text x="129" y="71">w</text>
        <text x="238" y="26">✓</text><text x="238" y="116">✓</text>
      </svg>
      <span>到达 w 后，仍有两条可走的边。</span>
    </div>
  </figure>
</template>

<style scoped>
.branch-choices { display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,255px),1fr)); gap: .75rem; margin: 1.5rem 0; }
.branch-choices > div { display: grid; justify-items: center; padding: .75rem .45rem; border: 1px solid var(--vp-c-divider); border-radius: .75rem; font-size: .93rem; text-align: center; }
svg { display: block; width: 100%; max-width: 320px; margin: .45rem 0; }
text { text-anchor: middle; dominant-baseline: central; font: 600 18px var(--vp-font-family-base); fill: var(--vp-c-text-1); }
circle { stroke: var(--vp-c-text-2); fill: var(--vp-c-bg-soft); }
.choice { stroke: var(--vp-c-brand-1); fill: var(--vp-c-brand-soft); stroke-width: 2.5; }
.labels text { fill: var(--vp-c-brand-1); font-size: 16px; }
.edges { fill: none; stroke: var(--vp-c-text-2); stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
span { font-size: .88rem; color: var(--vp-c-text-2); }
</style>
