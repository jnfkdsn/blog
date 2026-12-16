<template>
  <figure class="lm-fig architectures">
    <div class="types">
      <div class="route">
        <strong>双向编码器</strong>
        <div class="input">有空缺的句子</div>
        <div class="via">↓</div>
        <div class="stage source">
          <b>编码层 × 多层</b>
          双向自注意力<br>逐位置前馈
        </div>
        <div class="via">↓ 选空缺行</div>
        <div class="readout">遮盖词预测头</div>
        <div class="via">↓</div>
        <b>填回原词</b>
      </div>
      <div class="route">
        <strong>因果解码器</strong>
        <div class="input">已读前缀</div>
        <div class="via">↓</div>
        <div class="stage target">
          <b>解码层 × 多层</b>
          因果自注意力<br>逐位置前馈
        </div>
        <div class="via">↓ 选末行</div>
        <div class="readout">词表投影</div>
        <div class="via">↓</div>
        <b>续写下一项</b>
      </div>
      <div class="route joined">
        <strong>编码器与解码器</strong>
        <div class="pair">
          <div class="source">完整源句<br>↓<br>双向编码器</div>
          <div class="target">译文前缀<br>↓<br>因果自注意力</div>
        </div>
        <div class="pair labels"><span>键、值 ↘</span><span>↙ 查询</span></div>
        <div class="stage target">交叉注意力<br>逐位置前馈</div>
        <div class="via">↓ 末层的译文末行</div>
        <div class="readout">词表投影</div>
        <div class="via">↓</div>
        <b>续写下一个译词</b>
      </div>
    </div>
    <figcaption>三种读法各画一次预测。省略嵌入、归一化和残差。翻译时，每个解码层都先读译文，再读同一份编码结果，最后做逐位置前馈。</figcaption>
  </figure>
</template>
<style src="./figures.css"></style>
<style scoped>
.types{display:grid;grid-template-columns:1fr 1fr 1.45fr;gap:9px;font-size:13px;text-align:center}
.route{background:var(--panel);border-radius:10px;padding:12px 7px}
.route strong{display:block;font-size:15px;margin-bottom:12px}
.route b{display:block}
.input,.readout{background:var(--vp-c-bg-soft);padding:5px;border-radius:6px}
.stage,.pair>div{border-radius:6px;padding:6px 2px}
.stage b{margin-bottom:4px}
.via,.labels{color:var(--quiet);line-height:1.6;margin:3px 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:5px}
.source{background:var(--faint);color:var(--teal)}
.target{background:var(--wash);color:var(--blue)}
@media(max-width:680px){.types{grid-template-columns:1fr 1fr}.joined{grid-column:1/-1}.route strong{font-size:14px}}
@media(max-width:365px){.route{padding:8px 3px}.types{gap:5px}.route strong{font-size:13px}}
</style>
