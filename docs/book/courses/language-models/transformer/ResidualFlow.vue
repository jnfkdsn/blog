<template>
  <figure class="lm-fig flow">
    <div class="node">输入 X</div>
    <template v-for="(step,i) of ['多头自注意力与输出投影','逐位置前馈网络']" :key="i">
      <div class="split">
        <div class="lane">
          <div>归一化 {{i+1}}</div>↓
          <div>{{step}}</div>↓
          <strong>更新量 {{i?'F':'A'}}</strong>
        </div>
        <div class="keep"><span>原样传递 {{i?'R':'X'}}</span></div>
      </div>
      <div class="node">{{i?'Y = R + F':'R = X + A'}}</div>
    </template>
    <figcaption>沿左侧分支计算增量，沿右侧直接传递。第一次相加后，新的表示 R 同时进入下方两条路径。</figcaption>
  </figure>
</template>
<style src="./figures.css"></style>
<style scoped>
.flow{text-align:center;--rail:var(--blue)}
.node,.split{margin:auto;max-width:402px}
.node{border-radius:6px;padding:6px;background:var(--faint);color:var(--teal);font-weight:650}
.split{display:grid;grid-template-columns:2fr 1fr;align-items:stretch}
.lane,.keep{background:linear-gradient(90deg,transparent calc(50% - 1px),var(--rail) 0,var(--rail) calc(50% + 1px),transparent 0);position:relative}
.lane{--rail:var(--teal);padding:18px 0;margin-right:5px;color:var(--teal);background:none}
.lane::before,.keep::after,.lane::after{display:block;position:absolute;left:50%;color:var(--rail);line-height:18px;transform:translateX(-50%);content:'↓'}
.lane::before{top:0}
.keep::after,.lane::after{bottom:0;background:var(--vp-c-bg-soft)}
.lane div,.lane strong,.keep span{background:var(--panel);display:block;padding:5px 2px;border-radius:6px}
.lane div{color:var(--ink)}
.keep{display:grid;align-items:center;color:var(--blue);font-size:14px}
.keep span{background:var(--wash)}
</style>
